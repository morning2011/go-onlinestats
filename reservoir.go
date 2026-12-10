package onlinestats

import (
	"math"
	"math/rand"
)

// Reservoir is a bounded-size reservoir sample of a stream.
//
// The sampling procedure is the classic Algorithm R reservoir: the first
// capacity observations are kept in full; every later observation replaces a
// uniformly chosen retained observation with probability capacity/n, so every
// observation seen so far has the same probability of being retained.
//
// Mean and Var describe exactly the observations currently held in the
// reservoir. The statistics are computed from the retained set with a stable
// one-pass Welford accumulation after shifting every value by the first
// retained observation. The shift removes any large common offset (the
// variance is translation invariant and differences of nearby floats are
// exact), which keeps the relative error far below 1e-12 even for streams
// such as 1e12 plus tiny deviations, and constant streams report a variance
// of exactly zero.
type Reservoir struct {
	data []float64

	// n is the total number of observations pushed, including those discarded.
	n int
}

func NewReservoir(capacity int) *Reservoir {
	if capacity < 0 {
		capacity = 0
	}
	return &Reservoir{
		data: make([]float64, 0, capacity),
	}
}

func (r *Reservoir) Push(n float64) {

	index := r.n

	r.n++

	// not enough samples yet -- add it
	if index < cap(r.data) {
		r.data = append(r.data, n)
		return
	}

	ridx := rand.Intn(r.n) // == index+1, so we're 0..index inclusive

	if ridx >= len(r.data) {
		// ignore this one
		return
	}

	// replace one of our samples
	r.data[ridx] = n
}

// Len returns the number of observations currently retained.
func (r *Reservoir) Len() int {
	return len(r.data)
}

// statistics computes the mean and the unbiased sample variance of the
// currently retained observations in a single stable pass. The sample
// variance is NaN when fewer than two observations are retained; the mean is
// NaN when the reservoir is empty.
func (r *Reservoir) statistics() (mean, sampleVariance float64) {
	data := r.data
	count := len(data)
	if count == 0 {
		return math.NaN(), math.NaN()
	}

	// Shift by an anchor value so that a large common offset cannot be
	// lost in the running mean. Variance is invariant to this translation;
	// the mean is shifted back at the end.
	anchor := data[0]

	var shiftedMean, m2 float64
	for i, x := range data {
		y := x - anchor
		delta := y - shiftedMean
		shiftedMean += delta / float64(i+1)
		m2 += delta * (y - shiftedMean)
	}

	mean = anchor + shiftedMean

	if count < 2 {
		return mean, math.NaN()
	}
	return mean, m2 / float64(count-1)
}

// Mean returns the arithmetic mean of the currently retained observations.
// It returns NaN when the reservoir holds no observations.
func (r *Reservoir) Mean() float64 {
	mean, _ := r.statistics()
	return mean
}

// Var returns the unbiased sample variance (denominator Len()-1) of the
// currently retained observations. It returns NaN when fewer than two
// observations are retained, since the sample variance is not estimable then.
func (r *Reservoir) Var() float64 {
	_, variance := r.statistics()
	return variance
}

// Stddev returns the sample standard deviation of the currently retained
// observations. It returns NaN when the sample variance is not estimable.
func (r *Reservoir) Stddev() float64 {
	v := r.Var()
	if math.IsNaN(v) {
		return math.NaN()
	}
	if v < 0 {
		// Only possible as a rounding residual for an effectively constant
		// set; the true variance is non-negative.
		v = 0
	}
	return math.Sqrt(v)
}
