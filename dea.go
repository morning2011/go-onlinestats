package onlinestats

import (
	"math"
)

// http://www.drdobbs.com/tools/discontiguous-exponential-averaging/184410671
//
// DEA is the Discontiguous Exponential Averaging estimator from John C.
// Gunther's "Discontiguous Exponential Averaging" (Doctor Dobb's Journal,
// 1998), as ported by Jarkko Hietaniemi to the Perl Statistics::DEA module.
// It maintains exponentially decayed weighted moments for observations that
// arrive at uneven time intervals.
//
// alpha is the per-unit-time retention base in [0, 1): an observation's
// weight after dt time units is alpha^dt, so older evidence decays with
// characteristic time -1/log(alpha). maxDt is the largest gap that one new
// observation is allowed to fill in for: the weight assigned to a new
// observation is capped at 1-alpha^maxDt. Gaps longer than maxDt are
// treated as lost time.
//
// CompletenessFraction reports the accumulated decayed observation quality
// (the sensor coverage) at a query time. The value is always a fraction in
// [0, 1]: it is zero for an empty history, grows toward one as observations
// arrive at intervals shorter than maxDt, and decays with the same
// alpha-based law while no new observations arrive. All time-dependent
// quantities are differences between timestamps, so translating the whole
// time origin (sample and query times together) does not change the result.
type DEA struct {
	sumOfWeights            float64
	sumOfData               float64
	sumOfSquaredData        float64
	previousTime            float64
	alpha                   float64
	newDataWeightUpperBound float64

	// updates counts the observations incorporated so far. It makes the
	// empty-history contract explicit and keeps coverage well defined even
	// for a zero-value DEA or extreme query times.
	updates int
}

// NewDEA returns a DEA with decay base alpha and maximum gap maxDt.
func NewDEA(alpha float64, maxDt float64) *DEA {
	return &DEA{
		alpha:                   alpha,
		newDataWeightUpperBound: 1 - math.Pow(alpha, maxDt),

		// The canonical algorithm starts the clock at a time far in the
		// past (the Perl reference uses -1e38, "about IEEE -Infinity").
		// The first update therefore sees an infinite preceding gap:
		// the decay factor is zero and the first observation receives
		// exactly the capped new-data weight, independently of the
		// absolute timestamp used for the first sample. Initializing
		// the clock at the zero of the time origin instead made the
		// first interval depend on where the origin was placed.
		previousTime: -1e38,
	}
}

func (ew *DEA) Update(newData float64, t float64) {
	// Decay the accumulated mass of the previous history over the gap
	// since the last observation. For the first update previousTime is the
	// far-past sentinel, so the factor underflows to zero and no phantom
	// interval from the time origin enters the calculation.
	weightReductionFactor := math.Pow(ew.alpha, t-ew.previousTime)
	newDataWeight := minf(1-weightReductionFactor, ew.newDataWeightUpperBound)

	ew.sumOfWeights = weightReductionFactor*ew.sumOfWeights + newDataWeight
	ew.sumOfData = weightReductionFactor*ew.sumOfData + newDataWeight*newData
	ew.sumOfSquaredData = weightReductionFactor*ew.sumOfSquaredData + (newDataWeight * (newData * newData))
	ew.previousTime = t
	ew.updates++
}

// CompletenessFraction returns the exponential-decay coverage of the
// observations accumulated so far at time t.
//
// At the time of the last update the retained total weight is
// sumOfWeights; querying at t instead decays that mass by the factor
// alpha^(t-previousTime). The method is a pure read: it never advances
// previousTime or otherwise mutates the estimator, so querying at a late
// time (possibly repeatedly) has no effect on the statistics produced by
// later Updates.
//
// The returned value is clamped to [0, 1] so the coverage contract holds
// for every query time, including out-of-order or extreme timestamps and
// floating-point rounding at the boundary.
func (ew *DEA) CompletenessFraction(t float64) float64 {
	if ew.updates == 0 || ew.sumOfWeights == 0 {
		return 0
	}

	c := math.Pow(ew.alpha, t-ew.previousTime) * ew.sumOfWeights

	switch {
	case math.IsNaN(c):
		return 0
	case c <= 0:
		return 0
	case c >= 1:
		return 1
	default:
		return c
	}
}

func (ew *DEA) Mean() float64 {
	return (ew.sumOfData / ew.sumOfWeights)
}

func (ew *DEA) Var() float64 {
	m := ew.Mean()
	return (ew.sumOfSquaredData/ew.sumOfWeights - m*m)
}

func (ew *DEA) Stddev() float64 {
	return math.Sqrt(ew.Var())
}

func minf(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}
