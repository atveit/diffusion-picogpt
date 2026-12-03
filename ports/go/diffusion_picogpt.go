// diffusion_picogpt.go — Zero-dependency single-file Go inference for Diffusion-NanoGPT.
// Supports fp32 and per-row int8 DPIC v1 .bin weights, MDLM bidirectional diffusion,
// BD3-LM Block Diffusion, and confidence-based parallel unmasking.
//
// Build:
//   go build -o diffusion_picogpt diffusion_picogpt.go

package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
)

const (
	rmsEps  float32 = 1.1920929e-7
	evalEps float32 = 1e-3
)

type rawConfig struct {
	VocabSize      *int     `json:"vocab_size"`
	RealVocabSize  *int     `json:"real_vocab_size"`
	MaskID         *int     `json:"mask_id"`
	NumLayers      int      `json:"num_layers"`
	ModelDim       int      `json:"model_dim"`
	NumHeads       int      `json:"num_heads"`
	HeadDim        *int     `json:"head_dim"`
	LogitSoftcap   *float32 `json:"logit_softcap"`
	AttnScale      *float32 `json:"attn_scale"`
	UseUnetSkips   *bool    `json:"use_unet_skips"`
	UseValueEmbeds *bool    `json:"use_value_embeds"`
	UseTimeCond    *bool    `json:"use_time_cond"`
}

type Config struct {
	VocabSize      int
	RealVocabSize  int
	MaskID         int
	NumLayers      int
	ModelDim       int
	NumHeads       int
	HeadDim        int
	LogitSoftcap   float32
	AttnScale      float32
	UseUnetSkips   bool
	UseValueEmbeds bool
	UseTimeCond    bool
}

type Tensor struct {
	Shape  []int
	Dtype  uint32 // 0 = fp32, 1 = int8 per-row
	F32    []float32
	Scales []float32
	QData  []int8
}

func (t *Tensor) embedRow(idx int, dst []float32) {
	cols := t.Shape[1]
	base := idx * cols
	if t.Dtype == 0 {
		copy(dst[:cols], t.F32[base:base+cols])
		return
	}
	sc := t.Scales[idx]
	row := t.QData[base : base+cols]
	for c := 0; c < cols; c++ {
		dst[c] = float32(row[c]) * sc
	}
}

func (t *Tensor) matmulT(x []float32, tLen int, y []float32) {
	rows, cols := t.Shape[0], t.Shape[1]
	if t.Dtype == 0 {
		w := t.F32
		for i := 0; i < tLen; i++ {
			xt := x[i*cols : (i+1)*cols]
			yt := y[i*rows : (i+1)*rows]
			for r := 0; r < rows; r++ {
				wr := w[r*cols : (r+1)*cols]
				var acc float32
				for c := 0; c < cols; c++ {
					acc += xt[c] * wr[c]
				}
				yt[r] = acc
			}
		}
		return
	}
	for i := 0; i < tLen; i++ {
		xt := x[i*cols : (i+1)*cols]
		yt := y[i*rows : (i+1)*rows]
		for r := 0; r < rows; r++ {
			wr := t.QData[r*cols : (r+1)*cols]
			var acc float32
			for c := 0; c < cols; c++ {
				acc += xt[c] * float32(wr[c])
			}
			yt[r] = acc * t.Scales[r]
		}
	}
}

type Block struct {
	norm1, qkv, proj *Tensor
	veLamb           *float32
	norm2, fc, mProj *Tensor
}

type Model struct {
	cfg                          Config
	embed, normIn, normOut, head *Tensor
	skipWeights                  *Tensor
	valueEmbeds                  []*Tensor
	timeW1, timeB1, timeW2, timeB2 *Tensor
	blocks                       []Block
	qkvDim, mlpDim               int
}

func align4(n int) int { return (n + 3) &^ 3 }

func readU32(buf []byte, off *int) uint32 {
	v := binary.LittleEndian.Uint32(buf[*off : *off+4])
	*off += 4
	return v
}

func readF32Slice(buf []byte, off *int, count int) []float32 {
	out := make([]float32, count)
	for i := 0; i < count; i++ {
		out[i] = math.Float32frombits(readU32(buf, off))
	}
	return out
}

func die(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "error: "+format+"\n", args...)
	os.Exit(1)
}

func loadModel(path string) *Model {
	buf, err := os.ReadFile(path)
	if err != nil {
		die("cannot read %q: %v", path, err)
	}
	if len(buf) < 16 || string(buf[:4]) != "DPIC" {
		die("invalid DPIC file")
	}
	off := 4
	version := readU32(buf, &off)
	_ = readU32(buf, &off)
	cfgLen := int(readU32(buf, &off))
	if version != 1 {
		die("unsupported DPIC version %d", version)
	}
	var rc rawConfig
	if err := json.Unmarshal(buf[off:off+cfgLen], &rc); err != nil {
		die("invalid config JSON: %v", err)
	}
	off = align4(off + cfgLen)

	intOr := func(p *int, d int) int {
		if p != nil { return *p }
		return d
	}
	boolOr := func(p *bool, d bool) bool {
		if p != nil { return *p }
		return d
	}
	realVocab := intOr(rc.RealVocabSize, 50257)
	headDim := intOr(rc.HeadDim, rc.ModelDim/rc.NumHeads)
	softcap := float32(15.0)
	if rc.LogitSoftcap != nil {
		softcap = *rc.LogitSoftcap
	}
	var attnScale float32
	if rc.AttnScale != nil {
		attnScale = *rc.AttnScale
	} else if headDim == 128 {
		attnScale = 0.12
	} else {
		attnScale = float32(1.0 / math.Sqrt(float64(headDim)))
	}
	cfg := Config{
		VocabSize:      intOr(rc.VocabSize, 50258),
		RealVocabSize:  realVocab,
		MaskID:         intOr(rc.MaskID, realVocab),
		NumLayers:      rc.NumLayers,
		ModelDim:       rc.ModelDim,
		NumHeads:       rc.NumHeads,
		HeadDim:        headDim,
		LogitSoftcap:   softcap,
		AttnScale:      attnScale,
		UseUnetSkips:   boolOr(rc.UseUnetSkips, true),
		UseValueEmbeds: boolOr(rc.UseValueEmbeds, true),
		UseTimeCond:    boolOr(rc.UseTimeCond, false),
	}

	nTensors := int(readU32(buf, &off))
	tensors := make(map[string]*Tensor, nTensors)
	for i := 0; i < nTensors; i++ {
		nLen := int(readU32(buf, &off))
		name := string(buf[off : off+nLen])
		off = align4(off + nLen)
		ndim := int(readU32(buf, &off))
		shape := make([]int, ndim)
		nelem := 1
		for d := 0; d < ndim; d++ {
			shape[d] = int(readU32(buf, &off))
			nelem *= shape[d]
		}
		dtype := readU32(buf, &off)
		t := &Tensor{Shape: shape, Dtype: dtype}
		switch dtype {
		case 0:
			t.F32 = readF32Slice(buf, &off, nelem)
		case 1:
			rows, cols := shape[0], shape[1]
			t.Scales = readF32Slice(buf, &off, rows)
			count := rows * cols
			t.QData = make([]int8, count)
			for j := 0; j < count; j++ {
				t.QData[j] = int8(buf[off+j])
			}
			off = align4(off + count)
		default:
			die("unsupported tensor dtype %d", dtype)
		}
		tensors[name] = t
	}

	req := func(k string) *Tensor {
		t, ok := tensors[k]
		if !ok {
			die("missing tensor %q", k)
		}
		return t
	}

	m := &Model{
		cfg:     cfg,
		embed:   req("embed.weight"),
		normIn:  req("norm_in.gains"),
		normOut: req("norm_out.gains"),
		head:    req("lm_head.weight"),
		qkvDim:  cfg.NumHeads * cfg.HeadDim,
	}
	if cfg.UseValueEmbeds && cfg.NumLayers >= 2 {
		nVe := cfg.NumLayers / 2
		if nVe > 3 {
			nVe = 3
		}
		m.valueEmbeds = make([]*Tensor, nVe)
		for k := 0; k < nVe; k++ {
			m.valueEmbeds[k] = req(fmt.Sprintf("value_embeds.%d.weight", k))
		}
	}
	if cfg.UseUnetSkips && cfg.NumLayers >= 2 {
		m.skipWeights = req("skip_weights")
	}
	if cfg.UseTimeCond {
		if _, ok := tensors["time_embed.fc1.weight"]; ok {
			m.timeW1 = req("time_embed.fc1.weight")
			m.timeB1 = req("time_embed.fc1.bias")
			m.timeW2 = req("time_embed.fc2.weight")
			m.timeB2 = req("time_embed.fc2.bias")
		}
	}
	m.blocks = make([]Block, cfg.NumLayers)
	for i := 0; i < cfg.NumLayers; i++ {
		p := fmt.Sprintf("blocks.%d", i)
		var veLamb *float32
		if t, ok := tensors[p+".attn.ve_lamb"]; ok {
			v := t.F32[0]
			veLamb = &v
		}
		m.blocks[i] = Block{
			norm1:  req(p + ".norm1.gains"),
			qkv:    req(p + ".attn.qkv.weight"),
			proj:   req(p + ".attn.proj.weight"),
			veLamb: veLamb,
			norm2:  req(p + ".norm2.gains"),
			fc:     req(p + ".mlp.fc.weight"),
			mProj:  req(p + ".mlp.proj.weight"),
		}
	}
	m.mlpDim = m.blocks[0].fc.Shape[0]
	return m
}

func rmsNorm(src []float32, gains []float32, rows, dim int, dst []float32) {
	for r := 0; r < rows; r++ {
		s := src[r*dim : (r+1)*dim]
		d := dst[r*dim : (r+1)*dim]
		var ss float32
		for _, v := range s {
			ss += v * v
		}
		inv := float32(1.0 / math.Sqrt(float64(ss/float32(dim)+rmsEps)))
		if gains != nil {
			for i := 0; i < dim; i++ {
				d[i] = s[i] * inv * gains[i]
			}
		} else {
			for i := 0; i < dim; i++ {
				d[i] = s[i] * inv
			}
		}
	}
}

func rmsNormInplace(v []float32) {
	var ss float32
	for _, x := range v {
		ss += x * x
	}
	inv := float32(1.0 / math.Sqrt(float64(ss/float32(len(v))+rmsEps)))
	for i := range v {
		v[i] *= inv
	}
}

func applyRope(v []float32, pos int, freqs []float32) {
	half := len(v) / 2
	for i, freq := range freqs {
		theta := float64(pos) * float64(freq)
		s, c := float32(math.Sin(theta)), float32(math.Cos(theta))
		a, b := v[i], v[i+half]
		v[i] = a*c + b*s
		v[i+half] = -a*s + b*c
	}
}

func addTimeEmbed(m *Model, x, tVec []float32) {
	tLen := len(tVec)
	dIn, hDim, dOut := m.timeW1.Shape[1], m.timeW1.Shape[0], m.timeW2.Shape[0]
	half := dIn / 2
	denom := float64(half - 1)
	if denom < 1 {
		denom = 1
	}
	sinBuf := make([]float32, tLen*dIn)
	for t, tv := range tVec {
		for i := 0; i < half; i++ {
			freq := math.Exp(-math.Log(10000.0) * float64(i) / denom)
			arg := float64(tv) * freq
			sinBuf[t*dIn+i] = float32(math.Sin(arg))
			sinBuf[t*dIn+half+i] = float32(math.Cos(arg))
		}
	}
	h := make([]float32, tLen*hDim)
	m.timeW1.matmulT(sinBuf, tLen, h)
	for t := 0; t < tLen; t++ {
		for i := 0; i < hDim; i++ {
			v := h[t*hDim+i] + m.timeB1.F32[i]
			h[t*hDim+i] = v / (1.0 + float32(math.Exp(float64(-v))))
		}
	}
	out := make([]float32, tLen*dOut)
	m.timeW2.matmulT(h, tLen, out)
	for t := 0; t < tLen; t++ {
		for i := 0; i < dOut; i++ {
			x[t*dOut+i] += out[t*dOut+i] + m.timeB2.F32[i]
		}
	}
}

func forward(m *Model, xNoisy, xClean []int, blockSize int, tVals []float32) []float32 {
	c := &m.cfg
	l := len(xNoisy)
	isBlock := len(xClean) > 0
	tLen := l
	if isBlock {
		tLen = 2 * l
	}
	d, hCnt, hd, qd := c.ModelDim, c.NumHeads, c.HeadDim, m.qkvDim

	ids := make([]int, 0, tLen)
	pos := make([]int, 0, tLen)
	ids = append(ids, xNoisy...)
	for i := 0; i < l; i++ {
		pos = append(pos, i)
	}
	if isBlock {
		ids = append(ids, xClean...)
		for i := 0; i < l; i++ {
			pos = append(pos, i)
		}
	}

	halfRot := hd / 4
	freqs := make([]float32, halfRot)
	for i := 0; i < halfRot; i++ {
		frac := 0.0
		if halfRot > 1 {
			frac = float64(i) / float64(halfRot-1)
		}
		freqs[i] = float32(math.Pow(1.0/1024.0, frac))
	}

	x := make([]float32, tLen*d)
	for t, id := range ids {
		m.embed.embedRow(id, x[t*d:(t+1)*d])
	}
	xn := make([]float32, tLen*d)
	rmsNorm(x, m.normIn.F32, tLen, d, xn)
	copy(x, xn)

	if m.timeW1 != nil && len(tVals) > 0 {
		tVec := make([]float32, tLen)
		if isBlock {
			for i := 0; i < l; i++ {
				tVec[i] = tVals[i/blockSize]
			}
		} else {
			for i := 0; i < l; i++ {
				tVec[i] = tVals[0]
			}
		}
		addTimeEmbed(m, x, tVec)
	}

	ves := make([][]float32, len(m.valueEmbeds))
	for k, veW := range m.valueEmbeds {
		buf := make([]float32, tLen*qd)
		for t, id := range ids {
			veW.embedRow(id, buf[t*qd:(t+1)*qd])
		}
		ves[k] = buf
	}

	nSkips := 0
	if m.skipWeights != nil {
		nSkips = c.NumLayers / 2
	}
	decStart := c.NumLayers - nSkips
	skips := make([][]float32, 0, nSkips)

	qkv := make([]float32, tLen*3*qd)
	attnOut := make([]float32, tLen*qd)
	projOut := make([]float32, tLen*d)
	mlpH := make([]float32, tLen*m.mlpDim)
	scores := make([]float32, tLen)
	negInf := float32(math.Inf(-1))

	for layer, blk := range m.blocks {
		if nSkips > 0 && layer >= decStart {
			sw := m.skipWeights.F32[layer-decStart]
			sk := skips[len(skips)-1]
			skips = skips[:len(skips)-1]
			for i := range x {
				x[i] += sw * sk[i]
			}
		}

		rmsNorm(x, blk.norm1.F32, tLen, d, xn)
		blk.qkv.matmulT(xn, tLen, qkv)

		veIdx := -1
		if layer < len(ves) {
			veIdx = layer
		} else if layer >= c.NumLayers-len(ves) {
			veIdx = c.NumLayers - 1 - layer
		}
		if veIdx >= 0 && blk.veLamb != nil {
			lam := *blk.veLamb
			oneM := 1.0 - lam
			ve := ves[veIdx]
			for t := 0; t < tLen; t++ {
				vt := qkv[t*3*qd+2*qd : t*3*qd+3*qd]
				vet := ve[t*qd : (t+1)*qd]
				for j := 0; j < qd; j++ {
					vt[j] = oneM*vt[j] + lam*vet[j]
				}
			}
		}

		for t := 0; t < tLen; t++ {
			base := t * 3 * qd
			for h := 0; h < hCnt; h++ {
				qh := qkv[base+h*hd : base+(h+1)*hd]
				rmsNormInplace(qh)
				applyRope(qh, pos[t], freqs)
				kh := qkv[base+qd+h*hd : base+qd+(h+1)*hd]
				rmsNormInplace(kh)
				applyRope(kh, pos[t], freqs)
			}
		}

		for h := 0; h < hCnt; h++ {
			for qi := 0; qi < tLen; qi++ {
				qh := qkv[qi*3*qd+h*hd : qi*3*qd+(h+1)*hd]
				qClean := isBlock && qi >= l
				bq := 0
				if isBlock {
					bq = (qi % l) / blockSize
				}
				maxS := negInf
				for ki := 0; ki < tLen; ki++ {
					if isBlock {
						kClean := ki >= l
						bk := (ki % l) / blockSize
						var ok bool
						switch {
						case !qClean && !kClean:
							ok = bq == bk
						case !qClean && kClean:
							ok = bk < bq
						case qClean && kClean:
							ok = bk <= bq
						default:
							ok = false
						}
						if !ok {
							scores[ki] = negInf
							continue
						}
					}
					kh := qkv[ki*3*qd+qd+h*hd : ki*3*qd+qd+(h+1)*hd]
					var dot float32
					for j := 0; j < hd; j++ {
						dot += qh[j] * kh[j]
					}
					s := dot * c.AttnScale
					scores[ki] = s
					if s > maxS {
						maxS = s
					}
				}
				var sumE float32
				for ki := 0; ki < tLen; ki++ {
					var e float32
					if !math.IsInf(float64(scores[ki]), 0) {
						e = float32(math.Exp(float64(scores[ki] - maxS)))
					}
					scores[ki] = e
					sumE += e
				}
				invSum := 1.0 / sumE
				outH := attnOut[qi*qd+h*hd : qi*qd+(h+1)*hd]
				for j := range outH {
					outH[j] = 0
				}
				for ki := 0; ki < tLen; ki++ {
					w := scores[ki] * invSum
					if w == 0 {
						continue
					}
					vh := qkv[ki*3*qd+2*qd+h*hd : ki*3*qd+2*qd+(h+1)*hd]
					for j := 0; j < hd; j++ {
						outH[j] += w * vh[j]
					}
				}
			}
		}

		blk.proj.matmulT(attnOut, tLen, projOut)
		for i := range x {
			x[i] += projOut[i]
		}

		rmsNorm(x, blk.norm2.F32, tLen, d, xn)
		blk.fc.matmulT(xn, tLen, mlpH)
		for i, v := range mlpH {
			if v > 0 {
				mlpH[i] = v * v
			} else {
				mlpH[i] = 0
			}
		}
		blk.mProj.matmulT(mlpH, tLen, projOut)
		for i := range x {
			x[i] += projOut[i]
		}

		if nSkips > 0 && layer < nSkips {
			cp := make([]float32, len(x))
			copy(cp, x)
			skips = append(skips, cp)
		}
	}

	rmsNorm(x[:l*d], m.normOut.F32, l, d, xn[:l*d])
	logits := make([]float32, l*c.VocabSize)
	m.head.matmulT(xn[:l*d], l, logits)
	if c.LogitSoftcap > 0 {
		capV := float64(c.LogitSoftcap)
		cap2 := capV * capV
		for i, v := range logits {
			fv := float64(v)
			logits[i] = float32(capV * fv / math.Sqrt(fv*fv+cap2))
		}
	}
	return logits
}

func rngF32(state *uint64) float32 {
	*state += 0x9e3779b97f4a7c15
	z := *state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return float32((z^(z>>31))>>40) * (1.0 / 16777216.0)
}

type pair struct {
	val float32
	idx int
}

func sampleRow(row []float32, realVocab int, temperature float32, topK int, rng *uint64) (int, float32) {
	real := row[:realVocab]
	if temperature <= 0 {
		best, maxV := 0, real[0]
		for i := 1; i < realVocab; i++ {
			if real[i] > maxV {
				maxV, best = real[i], i
			}
		}
		var sum float32
		for _, v := range real {
			sum += float32(math.Exp(float64(v - maxV)))
		}
		return best, 1.0 / sum
	}
	pairs := make([]pair, realVocab)
	for i, v := range real {
		pairs[i] = pair{val: v / temperature, idx: i}
	}
	k := realVocab
	if topK > 0 && topK < realVocab {
		k = topK
		sort.Slice(pairs, func(i, j int) bool { return pairs[i].val > pairs[j].val })
	}
	slice := pairs[:k]
	maxV := float32(math.Inf(-1))
	for _, p := range slice {
		if p.val > maxV {
			maxV = p.val
		}
	}
	probs := make([]float32, k)
	var sum float32
	for i, p := range slice {
		probs[i] = float32(math.Exp(float64(p.val - maxV)))
		sum += probs[i]
	}
	r := rngF32(rng) * sum
	var cdf float32
	pick := k - 1
	for i, p := range probs {
		cdf += p
		if cdf >= r {
			pick = i
			break
		}
	}
	return slice[pick].idx, probs[pick] / sum
}

func unmaskStep(xView []int, logits []float32, vocab, realVocab int, masked []int, stepsLeft int, temperature float32, topK int, rng *uint64) {
	type cand struct {
		conf float32
		pos  int
		tok  int
	}
	cands := make([]cand, len(masked))
	for i, pos := range masked {
		tok, conf := sampleRow(logits[pos*vocab:(pos+1)*vocab], realVocab, temperature, topK, rng)
		cands[i] = cand{conf: conf, pos: pos, tok: tok}
	}
	sort.SliceStable(cands, func(i, j int) bool { return cands[i].conf > cands[j].conf })
	k := len(masked)
	if stepsLeft > 1 {
		k = (len(masked) + stepsLeft - 1) / stepsLeft
		if k < 1 {
			k = 1
		}
		if k > len(masked) {
			k = len(masked)
		}
	}
	for i := 0; i < k; i++ {
		xView[cands[i].pos] = cands[i].tok
	}
}

func generateMdlm(m *Model, seqLen, steps int, prompt, suffix []int, temperature float32, topK int, rng *uint64) []int {
	maskID, v, rv := m.cfg.MaskID, m.cfg.VocabSize, m.cfg.RealVocabSize
	x := make([]int, seqLen)
	for i := range x {
		x[i] = maskID
	}
	for i := 0; i < len(prompt) && i < seqLen; i++ {
		x[i] = prompt[i]
	}
	ns := len(suffix)
	if ns > seqLen {
		ns = seqLen
	}
	for i := 0; i < ns; i++ {
		x[seqLen-ns+i] = suffix[i]
	}
	for step := 0; step < steps; step++ {
		var masked []int
		for i, tok := range x {
			if tok == maskID {
				masked = append(masked, i)
			}
		}
		if len(masked) == 0 {
			break
		}
		t := float32(len(masked)) / float32(seqLen)
		if t < evalEps {
			t = evalEps
		}
		if t > 1.0 {
			t = 1.0
		}
		logits := forward(m, x, nil, 0, []float32{t})
		unmaskStep(x, logits, v, rv, masked, steps-step, temperature, topK, rng)
	}
	return x
}

func generateBlock(m *Model, numBlocks, blockSize, stepsPerBlock int, prompt []int, temperature float32, topK int, rng *uint64) []int {
	maskID, v, rv := m.cfg.MaskID, m.cfg.VocabSize, m.cfg.RealVocabSize
	total := numBlocks * blockSize
	xClean := make([]int, total)
	xNoisy := make([]int, total)
	for i := range xNoisy {
		xNoisy[i] = maskID
	}
	startBlk := 0
	if len(prompt) > 0 {
		np := len(prompt)
		if np > total {
			np = total
		}
		full := (np / blockSize) * blockSize
		copy(xClean[:full], prompt[:full])
		copy(xNoisy[:np], prompt[:np])
		startBlk = full / blockSize
	}
	for blk := startBlk; blk < numBlocks; blk++ {
		b0, b1 := blk*blockSize, (blk+1)*blockSize
		for step := 0; step < stepsPerBlock; step++ {
			var masked []int
			for i := 0; i < blockSize; i++ {
				if xNoisy[b0+i] == maskID {
					masked = append(masked, i)
				}
			}
			if len(masked) == 0 {
				break
			}
			tBlocks := make([]float32, blk+1)
			for b := 0; b < blk; b++ {
				tBlocks[b] = evalEps
			}
			t := float32(len(masked)) / float32(blockSize)
			if t < evalEps {
				t = evalEps
			}
			if t > 1.0 {
				t = 1.0
			}
			tBlocks[blk] = t
			logits := forward(m, xNoisy[:b1], xClean[:b1], blockSize, tBlocks)
			unmaskStep(xNoisy[b0:b1], logits[b0*v:b1*v], v, rv, masked, stepsPerBlock-step, temperature, topK, rng)
		}
		copy(xClean[b0:b1], xNoisy[b0:b1])
	}
	return xClean
}

func parseCSV(s string) []int {
	if s == "" {
		return nil
	}
	parts := strings.Split(s, ",")
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		v, err := strconv.Atoi(p)
		if err != nil {
			die("invalid int %q", p)
		}
		out = append(out, v)
	}
	return out
}

func main() {
	weights := flag.String("weights", "", "path to DPIC .bin weights")
	mode := flag.String("mode", "mdlm", "mode: mdlm, block, or forward")
	tokensS := flag.String("tokens", "", "comma-separated noisy token IDs for forward mode")
	cleanS := flag.String("clean-tokens", "", "comma-separated clean token IDs for block forward mode")
	promptS := flag.String("prompt-ids", "", "comma-separated prompt token IDs")
	suffixS := flag.String("suffix-ids", "", "comma-separated suffix token IDs")
	seqLen := flag.Int("seq-len", 64, "MDLM sequence length")
	steps := flag.Int("steps", 32, "denoising steps")
	blockSize := flag.Int("block-size", 16, "BD3-LM block size")
	numBlocks := flag.Int("num-blocks", 4, "BD3-LM number of blocks")
	temperature := flag.Float64("temperature", 0.8, "sampling temperature (0 for greedy)")
	topK := flag.Int("top-k", 50, "top-k sampling cutoff")
	seed := flag.Uint64("seed", 42, "PRNG seed")
	flag.Parse()

	if *weights == "" {
		fmt.Fprintf(os.Stderr, "usage: %s --weights <model.bin> [--mode mdlm|block|forward] ...\n", os.Args[0])
		os.Exit(1)
	}

	model := loadModel(*weights)
	rng := *seed
	switch *mode {
	case "forward":
		toks, clean := parseCSV(*tokensS), parseCSV(*cleanS)
		if len(toks) == 0 {
			die("--tokens required for forward mode")
		}
		logits := forward(model, toks, clean, *blockSize, nil)
		v, rv := model.cfg.VocabSize, model.cfg.RealVocabSize
		var sb strings.Builder
		sb.WriteString(`{"argmax":[`)
		for t := 0; t < len(toks); t++ {
			if t > 0 {
				sb.WriteByte(',')
			}
			best := 0
			for j := 1; j < rv; j++ {
				if logits[t*v+j] > logits[t*v+best] {
					best = j
				}
			}
			sb.WriteString(strconv.Itoa(best))
		}
		sb.WriteString(`],"logits":[`)
		for i, val := range logits {
			if i > 0 {
				sb.WriteByte(',')
			}
			sb.WriteString(strconv.FormatFloat(float64(val), 'g', 9, 32))
		}
		sb.WriteString("]}")
		fmt.Println(sb.String())
	case "block":
		out := generateBlock(model, *numBlocks, *blockSize, *steps, parseCSV(*promptS), float32(*temperature), *topK, &rng)
		strs := make([]string, len(out))
		for i, id := range out {
			strs[i] = strconv.Itoa(id)
		}
		fmt.Println(strings.Join(strs, " "))
	default:
		out := generateMdlm(model, *seqLen, *steps, parseCSV(*promptS), parseCSV(*suffixS), float32(*temperature), *topK, &rng)
		strs := make([]string, len(out))
		for i, id := range out {
			strs[i] = strconv.Itoa(id)
		}
		fmt.Println(strings.Join(strs, " "))
	}
}
