package onlinestats

// https://en.wikipedia.org/wiki/Mann%E2%80%93Whitney_U

import (
	"math"
	"sort"
)

// MannWhitney performs a Mann-Whitney U test for the two samples xs and ys
// and returns the two-tailed p-value for the null hypothesis that the two
// samples are drawn from the same distribution.
//
// When the pooled readings contain tied values, the p-value is computed
// from the exact null distribution of the rank sum conditional on the
// observed tie structure: every assignment of nA of the N pooled
// observations to the first sample is equally likely, and the midrank
// (average rank) of each tied group is used.  The two-tailed probability
// is the total mass of allocations whose U statistic is at least as far
// from its null expectation as the observed one, with no continuity
// correction (the observed boundary is included).
//
// When there are no ties at all, the original normal approximation (without
// continuity correction and without the tie variance correction) is used,
// as before.
func MannWhitney(xs, ys []float64) float64 {
	if len(xs) == 0 || len(ys) == 0 {
		// The rank-sum test is undefined for an empty sample; the
		// previous approximation also produced NaN in this case.
		return math.NaN()
	}

	if !mwHasTies(xs, ys) {
		return mannWhitneyNormalApprox(xs, ys)
	}

	return mannWhitneyExactWithTies(xs, ys)
}

// mwHasTies reports whether any pooled reading is repeated (including a
// repetition inside a single sample).
func mwHasTies(xs, ys []float64) bool {
	seen := make(map[float64]struct{}, len(xs)+len(ys))
	for _, v := range xs {
		if _, ok := seen[v]; ok {
			return true
		}
		seen[v] = struct{}{}
	}
	for _, v := range ys {
		if _, ok := seen[v]; ok {
			return true
		}
		seen[v] = struct{}{}
	}
	return false
}

// mannWhitneyNormalApprox is the original normal-approximation
// implementation, kept unchanged for tie-free samples.  It uses no
// continuity correction and the untied variance.
func mannWhitneyNormalApprox(xs, ys []float64) float64 {

	// floats in a map.. this feels dubious?
	data := make(map[float64][]int)

	for _, x := range xs {
		data[x] = append(data[x], 0)
	}

	for _, y := range ys {
		data[y] = append(data[y], 1)
	}

	floats := make([]float64, 0, len(data))

	for k := range data {
		floats = append(floats, k)
	}

	sort.Float64s(floats)

	var r [2]float64

	var idx = 1
	for _, f := range floats {
		dataf := data[f]
		l := len(dataf)
		var rank float64
		if l == 1 {
			rank = float64(idx)
		} else {
			rank = float64(idx) + float64(l-1)/2.0
		}
		for _, xy := range dataf {
			r[xy] += rank
		}
		idx += l
	}

	n1n2 := len(xs) * len(ys)

	idx = 0
	u := float64(n1n2+(len(xs)*(len(xs)+1))/2.0) - r[0]
	if u1 := float64(n1n2+(len(ys)*(len(ys)+1))/2.0) - r[1]; u > u1 {
		idx = 1
		u = u1
	}

	mu := float64(n1n2) / 2.0
	sigu := math.Sqrt(float64(n1n2*(len(xs)+len(ys)+1)) / 12.0)
	zu := math.Abs(u-mu) / sigu

	return 2 - 2*cdf(0, 1, zu)
}

func cdf(mean, stddev, x float64) float64 {
	return 0.5 + 0.5*math.Erf((x-mean)/(stddev*math.Sqrt2))
}

// mwGroup describes one distinct pooled reading.
type mwGroup struct {
	// size is the number of pooled observations sharing the value.
	size int
	// firstCount is the number of those observations belonging to the
	// canonical first sample A.
	firstCount int
	// twoMidRank is twice the group's midrank: for a group starting at
	// rank b (1-based) with size t, the midrank is b+(t-1)/2, so
	// twoMidRank = 2b+t-1.
	twoMidRank int
}

// mwTieStructure is the ordered tie-group decomposition of the pooled
// observations plus the observed doubled-U coordinate for sample A.
type mwTieStructure struct {
	groups []mwGroup
	nA     int
	nB     int
	// qObs is 2*U_A for the observed labeling (integer; U is a multiple
	// of 0.5 once midranks are used).
	qObs int
}

// mwBuildTieStructure sorts the pooled readings, forms midrank tie groups
// and orients the DP around the smaller sample.  For equal sample sizes a
// deterministic lexicographic tie-break on the sorted multisets makes
// swapping the two arguments drive the identical computation.
func mwBuildTieStructure(xs, ys []float64) mwTieStructure {
	ax, ay := xs, ys
	if len(ax) > len(ay) {
		ax, ay = ay, ax
	} else if len(ax) == len(ay) && !mwSortedLexLess(ax, ay) {
		ax, ay = ay, ax
	}

	nA := len(ax)
	nB := len(ay)
	n := nA + nB

	type mwItem struct {
		v float64
		a bool
	}
	items := make([]mwItem, 0, n)
	for _, v := range ax {
		items = append(items, mwItem{v: v, a: true})
	}
	for _, v := range ay {
		items = append(items, mwItem{v: v, a: false})
	}
	sort.SliceStable(items, func(i, j int) bool {
		return items[i].v < items[j].v
	})

	groups := make([]mwGroup, 0)
	rankStart := 1
	qObs := 0
	for i := 0; i < n; {
		j := i + 1
		for j < n && items[j].v == items[i].v {
			j++
		}
		t := j - i
		ca := 0
		for p := i; p < j; p++ {
			if items[p].a {
				ca++
			}
		}
		w := 2*rankStart + t - 1
		groups = append(groups, mwGroup{
			size:       t,
			firstCount: ca,
			twoMidRank: w,
		})
		qObs += ca * w
		rankStart += t
		i = j
	}
	qObs -= nA * (nA + 1)

	return mwTieStructure{groups: groups, nA: nA, nB: nB, qObs: qObs}
}

// mannWhitneyExactWithTies computes the exact two-tailed p-value against
// the permutation distribution induced by the observed tie structure.
func mannWhitneyExactWithTies(xs, ys []float64) float64 {
	st := mwBuildTieStructure(xs, ys)
	nA, nB := st.nA, st.nB
	center := nA * nB // 2 * E[U] = nA*nB in doubled-U coordinates

	deviation := st.qObs - center
	if deviation < 0 {
		deviation = -deviation
	}
	// Observed deviation zero means the observed arrangement sits at the
	// center of the null distribution: every allocation is at least as
	// extreme, so the two-tailed p is exactly 1.  This also covers the
	// fully degenerate case where all readings are equal.
	if deviation == 0 {
		return 1.0
	}

	qLow := center - deviation
	qHigh := center + deviation

	if mwDenseFeasible(nA, nB) {
		return mwExactTiesDense(st.groups, nA, nB, qLow, qHigh)
	}
	return mwExactTiesLogMap(st.groups, nA, nB, qLow, qHigh)
}

// mwDenseCellCount is the number of float64 cells the dense DP needs
// (row k is indexed by the partial doubled-U coordinate in [0, 2k(n-k)]).
func mwDenseCellCount(nA, nB int) int {
	n := nA + nB
	cells := 0
	for k := 0; k <= nA; k++ {
		cells += 2*k*(n-k) + 1
	}
	return cells
}

// mwDenseMaxCells bounds the dense engine's two working tables (~16 bytes
// per cell).  Beyond it the log-space map DP is used.
const mwDenseMaxCells = 12_000_000

func mwDenseFeasible(nA, nB int) bool {
	return mwDenseCellCount(nA, nB) <= mwDenseMaxCells
}

// mwChooseTable returns C(n,k) as float64 for all 0<=k<=n via the
// multiplicative recurrence (accurate to a few ulps for the sizes used).
func mwChooseTable(n int) [][]float64 {
	comb := make([][]float64, n+1)
	for nn := 0; nn <= n; nn++ {
		comb[nn] = make([]float64, nn+1)
		comb[nn][0] = 1
		for k := 1; k <= nn; k++ {
			comb[nn][k] = comb[nn][k-1] * float64(nn-k+1) / float64(k)
		}
	}
	return comb
}

// mwExactTiesDense is the high-performance exact DP.  It stores weighted
// allocation counts (zero means unreachable) in dense per-sample-size rows
// indexed by the partial doubled-U statistic
//
//	s = Q - k(k+1),  Q = sum k_j * twoMidRank_j
//
// which equals the final doubled U for k = nA.  Adding r labels from a
// group with doubled midrank w to a state with k labels shifts s by
// r*(w - 2k - r - 1) (non-negative for the ascending group order).
func mwExactTiesDense(groups []mwGroup, nA, nB, qLow, qHigh int) float64 {
	n := nA + nB
	comb := mwChooseTable(n)

	rowLen := func(k int) int { return 2*k*(n-k) + 1 }
	dp := make([][]float64, nA+1)
	next := make([][]float64, nA+1)
	for k := 0; k <= nA; k++ {
		L := rowLen(k)
		dp[k] = make([]float64, L)
		next[k] = make([]float64, L)
	}
	dp[0][0] = 1 // one empty allocation with s=0

	// hi[k] is the largest reachable index in dp[k].
	hi := make([]int, nA+1)
	nextHi := make([]int, nA+1)

	for _, g := range groups {
		t := g.size
		w := g.twoMidRank
		for k := 0; k <= nA; k++ {
			clear(next[k])
			nextHi[k] = 0
		}

		for k := 0; k <= nA; k++ {
			maxS := hi[k]
			row := dp[k]
			for s := 0; s <= maxS; s++ {
				lc := row[s]
				if lc == 0 {
					continue
				}
				rMax := t
				if remaining := nA - k; remaining < rMax {
					rMax = remaining
				}
				for r := 0; r <= rMax; r++ {
					nk := k + r
					ns := s + r*(w-2*k-r-1)
					next[nk][ns] += lc * comb[t][r]
					if ns > nextHi[nk] {
						nextHi[nk] = ns
					}
				}
			}
		}
		dp, next = next, dp
		hi, nextHi = nextHi, hi
	}

	var tail float64
	finalRow := dp[nA]
	for q, count := range finalRow {
		if count != 0 && (q <= qLow || q >= qHigh) {
			tail += count
		}
	}
	total := comb[n][nA] // C(N, nA)
	p := tail / total
	return mwClampP(p)
}

// mwExactTiesLogMap is the memory-safe fallback for very large tie
// structures.  It runs the same group convolution but keeps log-counts in
// sparse maps, so combination counts cannot overflow and extreme tails
// cannot underflow before the final exponentiation.
func mwExactTiesLogMap(groups []mwGroup, nA, nB, qLow, qHigh int) float64 {
	n := nA + nB

	logChoose := make([][]float64, n+1)
	for nn := 0; nn <= n; nn++ {
		logChoose[nn] = make([]float64, nn+1)
		for k := 1; k <= nn; k++ {
			logChoose[nn][k] = logChoose[nn][k-1] +
				math.Log(float64(nn-k+1)/float64(k))
		}
	}

	dp := make([]map[int]float64, nA+1)
	dp[0] = map[int]float64{0: 0.0}

	for _, g := range groups {
		next := make([]map[int]float64, nA+1)
		w := g.twoMidRank
		t := g.size
		for k := 0; k <= nA; k++ {
			current := dp[k]
			if len(current) == 0 {
				continue
			}
			for qSum, logCount := range current {
				rMax := t
				if remaining := nA - k; remaining < rMax {
					rMax = remaining
				}
				for r := 0; r <= rMax; r++ {
					nk := k + r
					nqSum := qSum + r*w
					value := logCount + logChoose[t][r]
					target := next[nk]
					if target == nil {
						target = make(map[int]float64)
						next[nk] = target
					}
					if existing, ok := target[nqSum]; ok {
						target[nqSum] = mwLogAdd(existing, value)
					} else {
						target[nqSum] = value
					}
				}
			}
		}
		dp = next
	}

	var logTail float64
	haveTail := false
	for qSum, logCount := range dp[nA] {
		q := qSum - nA*(nA+1)
		if q <= qLow || q >= qHigh {
			if !haveTail {
				logTail = logCount
				haveTail = true
			} else {
				logTail = mwLogAdd(logTail, logCount)
			}
		}
	}
	if !haveTail {
		// The observed allocation itself always belongs to a tail.
		return 0.0
	}

	logP := logTail - logChoose[n][nA]
	if logP > 0 {
		logP = 0 // guard against rounding giving p slightly above 1
	}
	return mwClampP(math.Exp(logP))
}

func mwClampP(p float64) float64 {
	if math.IsNaN(p) {
		return 0.0
	}
	if p > 1 {
		return 1
	}
	if p < 0 {
		return 0
	}
	return p
}

// mwLogAdd returns log(exp(a)+exp(b)) in a numerically stable way.
func mwLogAdd(a, b float64) float64 {
	if a < b {
		a, b = b, a
	}
	d := b - a
	if d < -745 {
		// exp(d) is below the smallest representable float64; the
		// smaller term is irrelevant at any required precision.
		return a
	}
	return a + math.Log1p(math.Exp(d))
}

// mwSortedLexLess reports whether the sorted copy of a is
// lexicographically smaller than the sorted copy of b.  It is only used
// to pick a canonical DP orientation for equal-length samples.
func mwSortedLexLess(a, b []float64) bool {
	sa := append([]float64(nil), a...)
	sb := append([]float64(nil), b...)
	sort.Float64s(sa)
	sort.Float64s(sb)
	for i := 0; i < len(sa) && i < len(sb); i++ {
		if sa[i] != sb[i] {
			return sa[i] < sb[i]
		}
	}
	return len(sa) < len(sb)
}
