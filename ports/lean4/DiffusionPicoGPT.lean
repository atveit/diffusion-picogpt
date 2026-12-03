import Std.Data.HashMap

/-!
# diffusion-picogpt in Lean 4 (Formally Verified BD3-LM Mask + Executable Inference)

Zero external dependencies (Lean 4.36 stdlib only):
- **Part 1**: Machine-checked formal proofs (zero `sorry`) of leak-freedom,
  reflexivity, and arbitrary-depth multi-layer isolation for the exact BD3-LM
  Block Diffusion attention mask `bd3Allows`.
- **Part 2**: Compact executable `DiffusionGPT` inference over `FloatArray`,
  reading `DPIC` v1 `.bin` checkpoints (`fp32` and per-row `int8`), directly
  executing the verified `bd3Allows` predicate inside attention, plus MDLM and
  Block Diffusion parallel unmasking samplers and `--verify` parity CLI.
-/

namespace DiffusionPicoGPT

-- ============================================================================
-- Part 1: Machine-Checked Formal Proofs for BD3-LM Block Diffusion Attention
-- ============================================================================

/-- Exact vectorized BD3-LM attention predicate over `[x_noisy (0..L-1), x_clean (L..2L-1)]`
    with block size `B`. Matches `diffusion_nanogpt/attention.py` and `diffusion_picogpt.py`:
    1. Noisy `q < L` attends to noisy `k < L` iff same block `k / B = q / B`.
    2. Noisy `q < L` attends to clean `k ≥ L` iff strictly earlier block `(k - L) / B < q / B`.
    3. Clean `q ≥ L` never attends to noisy `k < L`.
    4. Clean `q ≥ L` attends to clean `k ≥ L` iff block-causal `(k - L) / B ≤ (q - L) / B`. -/
def bd3Allows (L B q k : Nat) : Bool :=
  if q < L then
    if k < L then decide (k / B = q / B)
    else decide ((k - L) / B < q / B)
  else
    if k < L then false
    else decide ((k - L) / B ≤ (q - L) / B)

/-- No noisy token can attend to its own or any future clean block. -/
theorem bd3_no_future_clean_leakage (L B q k : Nat)
    (hq : q < L) (hk : k ≥ L) (h : (k - L) / B ≥ q / B) :
    bd3Allows L B q k = false := by
  simp [bd3Allows, hq, Nat.not_lt.mpr hk]; omega

/-- No noisy token can attend to noisy tokens from any other block. -/
theorem bd3_no_cross_block_noisy_leakage (L B q k : Nat)
    (hq : q < L) (hk : k < L) (h : k / B ≠ q / B) :
    bd3Allows L B q k = false := by
  simp [bd3Allows, hq, hk, h]

/-- No clean token can ever attend to any noisy token. -/
theorem bd3_clean_never_sees_noisy (L B q k : Nat)
    (hq : q ≥ L) (hk : k < L) :
    bd3Allows L B q k = false := by
  simp [bd3Allows, Nat.not_lt.mpr hq, hk]

/-- Every noisy token can attend to itself (no empty softmax row). -/
theorem bd3_noisy_block_reflexive (L B q : Nat)
    (hq : q < L) :
    bd3Allows L B q q = true := by
  simp [bd3Allows, hq]

/-- No clean token can attend to a strictly future clean block. -/
theorem bd3_clean_block_causal (L B q k : Nat)
    (hq : q ≥ L) (hk : k ≥ L) (h : (k - L) / B > (q - L) / B) :
    bd3Allows L B q k = false := by
  simp [bd3Allows, Nat.not_lt.mpr hq, Nat.not_lt.mpr hk]; omega

/-- Every position (noisy or clean) attends to itself, guaranteeing non-empty softmax rows. -/
theorem bd3_always_reflexive (L B q : Nat) :
    bd3Allows L B q q = true := by
  by_cases hq : q < L
  · exact bd3_noisy_block_reflexive L B q hq
  · simp [bd3Allows, hq]

/-- `bd3Allows` is transitive, forming a preorder across token positions. -/
theorem bd3_transitive (L B q m k : Nat)
    (hqm : bd3Allows L B q m = true) (hmk : bd3Allows L B m k = true) :
    bd3Allows L B q k = true := by
  by_cases hq : q < L <;> by_cases hm : m < L <;> by_cases hk : k < L <;>
    simp [bd3Allows, hq, hm, hk] at hqm hmk ⊢ <;> omega

/-- Information flow reachability across `d` stacked Transformer layers. -/
inductive Bd3Reaches (L B : Nat) : Nat → Nat → Nat → Prop where
  | zero (q : Nat) : Bd3Reaches L B 0 q q
  | step {d q m k : Nat} :
      bd3Allows L B q m = true → Bd3Reaches L B d m k → Bd3Reaches L B (d + 1) q k

/-- Arbitrary-depth multi-layer isolation: any key `k` influencing query `q` across `d` layers
    is already permitted in a single layer, ruling out indirect multi-hop leakage. -/
theorem bd3_multilayer_isolation (L B d q k : Nat)
    (hr : Bd3Reaches L B d q k) :
    bd3Allows L B q k = true := by
  induction hr with
  | zero q => exact bd3_always_reflexive L B q
  | step hqm _ ih => exact bd3_transitive L B _ _ _ hqm ih

-- ============================================================================
-- Part 2: Little-Endian Binary & Pure-Stdlib JSON Readers
-- ============================================================================

@[inline] def align4 (n : Nat) : Nat := ((n + 3) / 4) * 4

@[inline] def readU32 (b : ByteArray) (off : Nat) : UInt32 :=
  let b0 := (b.get! off).toUInt32
  let b1 := (b.get! (off + 1)).toUInt32
  let b2 := (b.get! (off + 2)).toUInt32
  let b3 := (b.get! (off + 3)).toUInt32
  b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24)

/-- IEEE-754 little-endian single-precision float32 -> Float64 decoder via `Float.ofBits`. -/
@[inline] def readF32 (b : ByteArray) (off : Nat) : Float :=
  let u := readU32 b off
  let sign : UInt64 := (u >>> 31).toUInt64 <<< 63
  let exp  : UInt32 := (u >>> 23) &&& 0xFF
  let frac : UInt32 := u &&& 0x7FFFFF
  if exp == 0 then
    if frac == 0 then Float.ofBits sign
    else
      -- Subnormal float32: (-1)^s * frac * 2^(-149)
      let v := frac.toNat.toFloat * Float.pow 2.0 (-149.0)
      if sign != 0 then -v else v
  else if exp == 0xFF then
    Float.ofBits (sign ||| ((0x7FF : UInt64) <<< 52) ||| (frac.toUInt64 <<< 29))
  else
    let e64 : UInt64 := (exp.toUInt64 + 896) <<< 52  -- 1023 - 127 = 896
    Float.ofBits (sign ||| e64 ||| (frac.toUInt64 <<< 29))

@[inline] def readI8 (b : ByteArray) (off : Nat) : Float :=
  let u := (b.get! off).toNat
  if u < 128 then u.toFloat else -((256 - u).toFloat)

/-- Minimal pure-stdlib JSON AST for reading `DPIC` configs and `test_reference.json`. -/
inductive Json where
  | null
  | bool (v : Bool)
  | num (v : Float) (intVal : Option Int)
  | str (v : String)
  | arr (xs : Array Json)
  | obj (kv : Array (String × Json))

namespace Json

def field? (j : Json) (key : String) : Option Json :=
  match j with
  | .obj kv => (kv.find? fun (k, _) => k == key).map Prod.snd
  | _ => none

def asNat? : Json → Option Nat
  | .num _ (some i) => if i ≥ 0 then some i.toNat else none
  | .num f none => if f ≥ 0.0 then some f.toUInt64.toNat else none
  | _ => none

def asFloat? : Json → Option Float
  | .num f _ => some f
  | _ => none

def asBool? : Json → Option Bool
  | .bool b => some b
  | _ => none

def asNatArray? : Json → Option (Array Nat)
  | .arr xs => xs.mapM asNat?
  | _ => none

def asFloatArray? : Json → Option FloatArray
  | .arr xs => Id.run do
    let mut out := FloatArray.emptyWithCapacity xs.size
    for x in xs do
      match x.asFloat? with
      | some f => out := out.push f
      | none => return none
    return some out
  | _ => none

private def skipWs (b : ByteArray) (i : Nat) : Nat := Id.run do
  let mut p := i
  while p < b.size do
    let c := b.get! p
    if c == 32 || c == 9 || c == 10 || c == 13 then p := p + 1 else break
  return p

private def parseStr (b : ByteArray) (i : Nat) : Except String (String × Nat) := Id.run do
  if i ≥ b.size || b.get! i != 34 then return .error s!"expected '\"' at {i}"
  let mut p := i + 1
  let mut bytes := ByteArray.empty
  while p < b.size do
    let c := b.get! p
    if c == 34 then
      return .ok (String.fromUTF8! bytes, p + 1)
    else if c == 92 then -- backslash
      p := p + 1
      if p ≥ b.size then return .error "unterminated escape"
      let e := b.get! p
      let outByte : UInt8 :=
        if e == 110 then 10 else if e == 114 then 13 else if e == 116 then 9 else e
      bytes := bytes.push outByte
      p := p + 1
    else
      bytes := bytes.push c
      p := p + 1
  return .error "unterminated string"

private def parseNum (b : ByteArray) (i : Nat) : Except String (Json × Nat) := Id.run do
  let mut p := i
  let mut neg := false
  if p < b.size && b.get! p == 45 then neg := true; p := p + 1
  let mut mant : Nat := 0
  let mut digits : Nat := 0
  while p < b.size && b.get! p ≥ 48 && b.get! p ≤ 57 do
    mant := mant * 10 + (b.get! p - 48).toNat
    digits := digits + 1
    p := p + 1
  if digits == 0 then return .error s!"expected digit at {i}"
  let mut hasFrac := false
  let mut fracDigits : Nat := 0
  if p < b.size && b.get! p == 46 then
    hasFrac := true; p := p + 1
    while p < b.size && b.get! p ≥ 48 && b.get! p ≤ 57 do
      if digits < 19 then
        mant := mant * 10 + (b.get! p - 48).toNat
        fracDigits := fracDigits + 1
        digits := digits + 1
      p := p + 1
  let mut expVal : Int := 0
  let mut hasExp := false
  if p < b.size && (b.get! p == 101 || b.get! p == 69) then
    hasExp := true; p := p + 1
    let mut expNeg := false
    if p < b.size && b.get! p == 45 then expNeg := true; p := p + 1
    else if p < b.size && b.get! p == 43 then p := p + 1
    let mut eAbs : Nat := 0
    while p < b.size && b.get! p ≥ 48 && b.get! p ≤ 57 do
      eAbs := eAbs * 10 + (b.get! p - 48).toNat
      p := p + 1
    expVal := if expNeg then -(Int.ofNat eAbs) else Int.ofNat eAbs
  let netExp : Int := expVal - Int.ofNat fracDigits
  let mag :=
    if netExp < 0 then Float.ofScientific mant true (-netExp).toNat
    else Float.ofScientific mant false netExp.toNat
  let f := if neg then -mag else mag
  let iv := if !hasFrac && !hasExp then some (if neg then -(Int.ofNat mant) else Int.ofNat mant) else none
  return .ok (.num f iv, p)

partial def parseVal (b : ByteArray) (i : Nat) : Except String (Json × Nat) := do
  let p := skipWs b i
  if p ≥ b.size then throw "unexpected EOF in JSON"
  let c := b.get! p
  if c == 34 then
    let (s, p') ← parseStr b p
    pure (.str s, p')
  else if c == 123 then -- '{'
    let mut p' := skipWs b (p + 1)
    let mut kv : Array (String × Json) := #[]
    if p' < b.size && b.get! p' == 125 then return (.obj kv, p' + 1)
    while true do
      let (k, p1) ← parseStr b (skipWs b p')
      let p2 := skipWs b p1
      if p2 ≥ b.size || b.get! p2 != 58 then throw s!"expected ':' at {p2}"
      let (v, p3) ← parseVal b (p2 + 1)
      kv := kv.push (k, v)
      let p4 := skipWs b p3
      if p4 < b.size && b.get! p4 == 44 then p' := p4 + 1
      else if p4 < b.size && b.get! p4 == 125 then return (.obj kv, p4 + 1)
      else throw s!"expected ',' or '}}' at {p4}"
    throw "unreachable"
  else if c == 91 then -- '['
    let mut p' := skipWs b (p + 1)
    let mut xs : Array Json := #[]
    if p' < b.size && b.get! p' == 93 then return (.arr xs, p' + 1)
    while true do
      let (v, p1) ← parseVal b p'
      xs := xs.push v
      let p2 := skipWs b p1
      if p2 < b.size && b.get! p2 == 44 then p' := p2 + 1
      else if p2 < b.size && b.get! p2 == 93 then return (.arr xs, p2 + 1)
      else throw s!"expected ',' or ']' at {p2}"
    throw "unreachable"
  else if c == 116 then -- true
    pure (.bool true, p + 4)
  else if c == 102 then -- false
    pure (.bool false, p + 5)
  else if c == 110 then -- null
    pure (.null, p + 4)
  else
    parseNum b p

def parse (b : ByteArray) : Except String Json := do
  let (v, _) ← parseVal b 0
  pure v

end Json

-- ============================================================================
-- Part 3: DPIC v1 Binary Weight Loader (fp32 + per-row int8)
-- ============================================================================

structure Config where
  vocabSize      : Nat
  realVocabSize  : Nat
  maskId         : Nat
  numLayers      : Nat
  modelDim       : Nat
  numHeads       : Nat
  headDim        : Nat
  logitSoftcap   : Float
  useUnetSkips   : Bool
  useValueEmbeds : Bool
  useTimeCond    : Bool
  attnScale      : Option Float
  quantMode      : Nat

structure Tensor where
  shape : Array Nat
  data  : FloatArray
deriving Inhabited

structure Model where
  cfg     : Config
  tensors : Std.HashMap String Tensor

def parseConfig (j : Json) (quantMode : Nat) : IO Config := do
  let reqNat k := match (j.field? k).bind Json.asNat? with
    | some v => pure v
    | none => throw (IO.userError s!"missing config nat '{k}'")
  let optNat k d := ((j.field? k).bind Json.asNat?).getD d
  let optBool k d := ((j.field? k).bind Json.asBool?).getD d
  let optFloat k d := ((j.field? k).bind Json.asFloat?).getD d
  pure {
    vocabSize      := ← reqNat "vocab_size"
    realVocabSize  := optNat "real_vocab_size" 50257
    maskId         := optNat "mask_id" 50257
    numLayers      := ← reqNat "num_layers"
    modelDim       := ← reqNat "model_dim"
    numHeads       := ← reqNat "num_heads"
    headDim        := ← reqNat "head_dim"
    logitSoftcap   := optFloat "logit_softcap" 15.0
    useUnetSkips   := optBool "use_unet_skips" true
    useValueEmbeds := optBool "use_value_embeds" true
    useTimeCond    := optBool "use_time_cond" false
    attnScale      := (j.field? "attn_scale").bind Json.asFloat?
    quantMode      := quantMode
  }

def loadModel (path : System.FilePath) : IO Model := do
  let b ← IO.FS.readBinFile path
  if b.size < 16 || String.fromUTF8! (b.extract 0 4) != "DPIC" then
    throw (IO.userError s!"invalid DPIC magic in {path}")
  let ver := (readU32 b 4).toNat
  if ver != 1 then throw (IO.userError s!"unsupported DPIC version {ver}")
  let qmode := (readU32 b 8).toNat
  let cfgLen := (readU32 b 12).toNat
  let cfgJson ← match Json.parse (b.extract 16 (16 + cfgLen)) with
    | .ok j => pure j
    | .error e => throw (IO.userError s!"config JSON error: {e}")
  let cfg ← parseConfig cfgJson qmode
  let mut off := align4 (16 + cfgLen)
  let nTensors := (readU32 b off).toNat
  off := off + 4
  let mut map : Std.HashMap String Tensor := Std.HashMap.emptyWithCapacity nTensors
  for _ in [0:nTensors] do
    let nameLen := (readU32 b off).toNat; off := off + 4
    let name := String.fromUTF8! (b.extract off (off + nameLen))
    off := align4 (off + nameLen)
    let ndim := (readU32 b off).toNat; off := off + 4
    let mut shape := Array.mkEmpty ndim
    let mut prod := 1
    for _ in [0:ndim] do
      let d := (readU32 b off).toNat; off := off + 4
      shape := shape.push d
      prod := prod * d
    let dtype := (readU32 b off).toNat; off := off + 4
    if dtype == 0 then
      let mut data := FloatArray.emptyWithCapacity prod
      for k in [0:prod] do
        data := data.push (readF32 b (off + 4 * k))
      off := off + 4 * prod
      map := map.insert name { shape, data }
    else if dtype == 1 then
      let rows := shape[0]!
      let cols := shape[1]!
      let scaleOff := off
      off := off + 4 * rows
      let mut data := FloatArray.emptyWithCapacity (rows * cols)
      for r in [0:rows] do
        let s := readF32 b (scaleOff + 4 * r)
        let rowOff := off + r * cols
        for c in [0:cols] do
          data := data.push (readI8 b (rowOff + c) * s)
      off := align4 (off + rows * cols)
      map := map.insert name { shape, data }
    else
      throw (IO.userError s!"unsupported tensor dtype {dtype} for {name}")
  pure { cfg, tensors := map }

def Model.getTensor! (m : Model) (name : String) : Tensor :=
  match m.tensors.get? name with
  | some t => t
  | none => panic! s!"missing tensor '{name}'"

-- ============================================================================
-- Part 4: FloatArray DiffusionGPT Forward Pass (MDLM + BD3-LM)
-- ============================================================================

private def rmsEps : Float := 1.1920928955078125e-7 -- np.finfo(np.float32).eps

def rmsNorm (x : FloatArray) (rows dim : Nat) (gains? : Option FloatArray := none) : FloatArray := Id.run do
  let mut out := FloatArray.emptyWithCapacity (rows * dim)
  let invDim := 1.0 / dim.toFloat
  for r in [0:rows] do
    let base := r * dim
    let mut ss := 0.0
    for c in [0:dim] do
      let v := x.get! (base + c)
      ss := ss + v * v
    let inv := 1.0 / Float.sqrt (ss * invDim + rmsEps)
    match gains? with
    | some g =>
      for c in [0:dim] do
        out := out.push (x.get! (base + c) * inv * g.get! c)
    | none =>
      for c in [0:dim] do
        out := out.push (x.get! (base + c) * inv)
  return out

/-- Half-truncated RoPE with explicit per-token positions (shared across noisy/clean in BD3-LM). -/
def applyRope (x : FloatArray) (T H D : Nat) (positions : Array Nat) : FloatArray := Id.run do
  let halfD := D / 2
  let halfRot := D / 4
  let mut freqs := FloatArray.emptyWithCapacity halfD
  for i in [0:halfD] do
    let f :=
      if i < halfRot then
        if halfRot ≤ 1 then 1.0
        else Float.pow (1.0 / 1024.0) (i.toFloat / (halfRot - 1).toFloat)
      else 0.0
    freqs := freqs.push f
  let mut out := FloatArray.emptyWithCapacity (T * H * D)
  for _ in [0:T * H * D] do out := out.push 0.0
  for t in [0:T] do
    let pos := (positions[t]!).toFloat
    for h in [0:H] do
      let base := (t * H + h) * D
      for i in [0:halfD] do
        let theta := pos * freqs.get! i
        let c := Float.cos theta
        let s := Float.sin theta
        let x1 := x.get! (base + i)
        let x2 := x.get! (base + halfD + i)
        out := out.set! (base + i) (x1 * c + x2 * s)
        out := out.set! (base + halfD + i) (-x1 * s + x2 * c)
  return out

/-- Matrix multiply `x [T, inDim] @ w.T [inDim, outDim]` where `w` is stored row-major `[outDim, inDim]`. -/
def linear (x : FloatArray) (T inDim : Nat) (w : FloatArray) (outDim : Nat) : FloatArray := Id.run do
  let mut out := FloatArray.emptyWithCapacity (T * outDim)
  for t in [0:T] do
    let xOff := t * inDim
    for o in [0:outDim] do
      let wOff := o * inDim
      let mut acc := 0.0
      for i in [0:inDim] do
        acc := acc + x.get! (xOff + i) * w.get! (wOff + i)
      out := out.push acc
  return out

def gather (table : FloatArray) (ids : Array Nat) (dim : Nat) : FloatArray := Id.run do
  let mut out := FloatArray.emptyWithCapacity (ids.size * dim)
  for id in ids do
    let base := id * dim
    for c in [0:dim] do
      out := out.push (table.get! (base + c))
  return out

def addVec (a b : FloatArray) : FloatArray := Id.run do
  let mut out := FloatArray.emptyWithCapacity a.size
  for i in [0:a.size] do out := out.push (a.get! i + b.get! i)
  return out

def addScaled (a b : FloatArray) (s : Float) : FloatArray := Id.run do
  let mut out := FloatArray.emptyWithCapacity a.size
  for i in [0:a.size] do out := out.push (a.get! i + s * b.get! i)
  return out

/-- Fused QKV attention with optional value embeddings, QK-Norm, half-truncated RoPE,
    and directly invoking the formally verified `bd3Allows` mask for Block Diffusion. -/
def attention (x : FloatArray) (T H D : Nat) (wQkv wProj : FloatArray)
    (positions : Array Nat) (scale : Float) (blockMask? : Option (Nat × Nat))
    (ve? : Option FloatArray) (veLamb? : Option Float) : FloatArray := Id.run do
  let C := H * D
  let qkv := linear x T C wQkv (3 * C)
  let mut q := FloatArray.emptyWithCapacity (T * C)
  let mut k := FloatArray.emptyWithCapacity (T * C)
  let mut v := FloatArray.emptyWithCapacity (T * C)
  for t in [0:T] do
    let base := t * 3 * C
    for c in [0:C] do q := q.push (qkv.get! (base + c))
    for c in [0:C] do k := k.push (qkv.get! (base + C + c))
    for c in [0:C] do v := v.push (qkv.get! (base + 2 * C + c))
  match ve?, veLamb? with
  | some ve, some lam =>
    let oneMinus := 1.0 - lam
    let mut vMix := FloatArray.emptyWithCapacity (T * C)
    for i in [0:T * C] do vMix := vMix.push (oneMinus * v.get! i + lam * ve.get! i)
    v := vMix
  | _, _ => pure ()
  q := applyRope (rmsNorm q (T * H) D none) T H D positions
  k := applyRope (rmsNorm k (T * H) D none) T H D positions
  let mut attnOut := FloatArray.emptyWithCapacity (T * C)
  for _ in [0:T * C] do attnOut := attnOut.push 0.0
  let mut scores := FloatArray.emptyWithCapacity T
  for _ in [0:T] do scores := scores.push 0.0
  for h in [0:H] do
    for qi in [0:T] do
      let qOff := (qi * H + h) * D
      let mut maxS := -1.0e30
      for ki in [0:T] do
        let allowed : Bool := match blockMask? with
          | none => true
          | some (L, B) => bd3Allows L B qi ki
        if allowed then
          let kOff := (ki * H + h) * D
          let mut dot := 0.0
          for d in [0:D] do dot := dot + q.get! (qOff + d) * k.get! (kOff + d)
          let s := dot * scale
          scores := scores.set! ki s
          if s > maxS then maxS := s
        else
          scores := scores.set! ki (-1.0e30)
      let mut sumExp := 0.0
      for ki in [0:T] do
        let allowed : Bool := match blockMask? with
          | none => true
          | some (L, B) => bd3Allows L B qi ki
        if allowed then
          let e := Float.exp (scores.get! ki - maxS)
          scores := scores.set! ki e
          sumExp := sumExp + e
        else
          scores := scores.set! ki 0.0
      let invSum := 1.0 / sumExp
      let oOff := (qi * H + h) * D
      for d in [0:D] do
        let mut acc := 0.0
        for ki in [0:T] do
          let w := scores.get! ki
          if w != 0.0 then acc := acc + w * v.get! ((ki * H + h) * D + d)
        attnOut := attnOut.set! (oOff + d) (acc * invSum)
  return linear attnOut T C wProj C

/-- ReLU-squared feed-forward block: `relu(x @ fc.T)^2 @ proj.T`. -/
def mlp (x : FloatArray) (T C ffnDim : Nat) (wFc wProj : FloatArray) : FloatArray := Id.run do
  let h := linear x T C wFc ffnDim
  let mut act := FloatArray.emptyWithCapacity h.size
  for i in [0:h.size] do
    let v := h.get! i
    let r := if v > 0.0 then v else 0.0
    act := act.push (r * r)
  return linear act T ffnDim wProj C

/-- Optional sinusoidal continuous-time conditioning MLP. -/
def timeEmbed (tVec : FloatArray) (w1 b1 w2 b2 : FloatArray) (inDim hidDim outDim : Nat) : FloatArray := Id.run do
  let T := tVec.size
  let half := inDim / 2
  let denom := (max (half - 1) 1).toFloat
  let log10k := Float.log 10000.0
  let mut feats := FloatArray.emptyWithCapacity (T * inDim)
  for t in [0:T] do
    let tv := tVec.get! t
    for i in [0:half] do
      let f := Float.exp (-log10k * i.toFloat / denom)
      feats := feats.push (Float.sin (tv * f))
    for i in [0:half] do
      let f := Float.exp (-log10k * i.toFloat / denom)
      feats := feats.push (Float.cos (tv * f))
  let h1 := linear feats T inDim w1 hidDim
  let mut silu := FloatArray.emptyWithCapacity (T * hidDim)
  for t in [0:T] do
    for j in [0:hidDim] do
      let v := h1.get! (t * hidDim + j) + b1.get! j
      silu := silu.push (v / (1.0 + Float.exp (-v)))
  let h2 := linear silu T hidDim w2 outDim
  let mut out := FloatArray.emptyWithCapacity (T * outDim)
  for t in [0:T] do
    for j in [0:outDim] do
      out := out.push (h2.get! (t * outDim + j) + b2.get! j)
  return out

/-- Exact `DiffusionGPT` forward pass for MDLM (`xClean? = none`) or vectorized BD3-LM (`xClean? = some`). -/
def forward (m : Model) (tokenIds : Array Nat) (xClean? : Option (Array Nat) := none)
    (blockSize? : Option Nat := none) (t? : Option FloatArray := none) : FloatArray := Id.run do
  let cfg := m.cfg
  let L := tokenIds.size
  let (ids, positions, blockMask?) := match xClean?, blockSize? with
    | some xc, some B =>
      let pos := Array.range L ++ Array.range L
      (tokenIds ++ xc, pos, some (L, B))
    | _, _ => (tokenIds, Array.range L, none)
  let T := ids.size
  let C := cfg.modelDim
  let H := cfg.numHeads
  let D := cfg.headDim
  let mut x := rmsNorm (gather (m.getTensor! "embed.weight").data ids C) T C (some (m.getTensor! "norm_in.gains").data)
  if cfg.useTimeCond then
    match t?, m.tensors.get? "time_embed.fc1.weight" with
    | some tArr, some w1 =>
      let b1 := m.getTensor! "time_embed.fc1.bias"
      let w2 := m.getTensor! "time_embed.fc2.weight"
      let b2 := m.getTensor! "time_embed.fc2.bias"
      let mut tVec := FloatArray.emptyWithCapacity T
      match xClean?, blockSize? with
      | some _, some B =>
        for bi in [0:tArr.size] do
          for _ in [0:B] do tVec := tVec.push (tArr.get! bi)
        for _ in [0:L] do tVec := tVec.push 0.0
      | _, _ =>
        for i in [0:L] do tVec := tVec.push (tArr.get! (if i < tArr.size then i else 0))
      x := addVec x (timeEmbed tVec w1.data b1.data w2.data b2.data w1.shape[1]! w1.shape[0]! w2.shape[0]!)
    | _, _ => pure ()
  let nLayers := cfg.numLayers
  let scale := cfg.attnScale.getD (if D == 128 then 0.12 else 1.0 / Float.sqrt D.toFloat)
  let nVe := if cfg.useValueEmbeds && nLayers ≥ 2 then min 3 (nLayers / 2) else 0
  let mut ves : Array FloatArray := Array.mkEmpty nVe
  for k in [0:nVe] do
    ves := ves.push (gather (m.getTensor! s!"value_embeds.{k}.weight").data ids C)
  let nSkips := if cfg.useUnetSkips && nLayers ≥ 2 then nLayers / 2 else 0
  let decStart := nLayers - nSkips
  let mut skips : Array FloatArray := #[]
  for i in [0:nLayers] do
    if nSkips > 0 && i ≥ decStart then
      let sk := skips.back!
      skips := skips.pop
      let sw := (m.getTensor! "skip_weights").data.get! (i - decStart)
      x := addScaled x sk sw
    let veIdx? :=
      if i < nVe then some i
      else if i ≥ nLayers - nVe then some (nLayers - 1 - i)
      else none
    let p := s!"blocks.{i}"
    let ve? := veIdx?.map fun k => ves[k]!
    let veLamb? := (m.tensors.get? s!"{p}.attn.ve_lamb").map fun t => t.data.get! 0
    let aOut := attention (rmsNorm x T C (some (m.getTensor! s!"{p}.norm1.gains").data)) T H D
      (m.getTensor! s!"{p}.attn.qkv.weight").data (m.getTensor! s!"{p}.attn.proj.weight").data
      positions scale blockMask? ve? veLamb?
    x := addVec x aOut
    let fc := m.getTensor! s!"{p}.mlp.fc.weight"
    let mOut := mlp (rmsNorm x T C (some (m.getTensor! s!"{p}.norm2.gains").data)) T C
      fc.shape[0]! fc.data (m.getTensor! s!"{p}.mlp.proj.weight").data
    x := addVec x mOut
    if nSkips > 0 && i < nSkips then
      skips := skips.push x
  x := rmsNorm x T C (some (m.getTensor! "norm_out.gains").data)
  let mut xNoisy := FloatArray.emptyWithCapacity (L * C)
  for i in [0:L * C] do xNoisy := xNoisy.push (x.get! i)
  let lmHead := m.getTensor! "lm_head.weight"
  let raw := linear xNoisy L C lmHead.data lmHead.shape[0]!
  let cap := cfg.logitSoftcap
  if cap > 0.0 then
    let capSq := cap * cap
    let mut capped := FloatArray.emptyWithCapacity raw.size
    for i in [0:raw.size] do
      let v := raw.get! i
      capped := capped.push (cap * v / Float.sqrt (v * v + capSq))
    return capped
  else
    return raw

-- ============================================================================
-- Part 5: Confidence-Based Parallel Unmasking Samplers (MDLM & Block Diffusion)
-- ============================================================================

structure Rng where state : UInt64

def Rng.nextFloat (r : Rng) : Float × Rng :=
  let s := r.state ^^^ (r.state >>> 12)
  let s := s ^^^ (s <<< 25)
  let s := s ^^^ (s >>> 27)
  let out := s * (0x2545F4914F6CDD1D : UInt64)
  let u := (out >>> 11).toNat.toFloat / 9007199254740992.0 -- 2^53
  (u, { state := if s == 0 then 1 else s })

def sampleRow (logits : FloatArray) (rowOff realV : Nat) (temp : Float) (topK : Nat) (rng : Rng) :
    Nat × Float × Rng := Id.run do
  if temp ≤ 0.0 then
    let mut bestIdx := 0
    let mut bestVal := logits.get! rowOff
    for v in [1:realV] do
      let x := logits.get! (rowOff + v)
      if x > bestVal then bestVal := x; bestIdx := v
    let mut sumExp := 0.0
    for v in [0:realV] do sumExp := sumExp + Float.exp (logits.get! (rowOff + v) - bestVal)
    return (bestIdx, 1.0 / sumExp, rng)
  let mut pairs : Array (Nat × Float) := Array.mkEmpty realV
  for v in [0:realV] do pairs := pairs.push (v, logits.get! (rowOff + v) / temp)
  let sorted := pairs.qsort fun a b => a.2 > b.2
  let k := if topK > 0 && topK < realV then topK else realV
  let maxS := sorted[0]!.2
  let mut probs := FloatArray.emptyWithCapacity k
  let mut sumExp := 0.0
  for i in [0:k] do
    let e := Float.exp (sorted[i]!.2 - maxS)
    probs := probs.push e
    sumExp := sumExp + e
  let (u, rng') := rng.nextFloat
  let mut cdf := 0.0
  for i in [0:k] do
    let p := probs.get! i / sumExp
    cdf := cdf + p
    if u ≤ cdf || i + 1 == k then return (sorted[i]!.1, p, rng')
  return (sorted[0]!.1, 1.0, rng')

def unmaskStep (x : Array Nat) (logits : FloatArray) (V realV maskId stepsLeft : Nat)
    (temp : Float) (topK : Nat) (rng : Rng) : Array Nat × Rng := Id.run do
  let mut masked : Array Nat := #[]
  for i in [0:x.size] do if x[i]! == maskId then masked := masked.push i
  if masked.isEmpty then return (x, rng)
  let mut r := rng
  let mut preds : Array (Nat × Nat × Float) := Array.mkEmpty masked.size
  for pos in masked do
    let (tok, conf, r') := sampleRow logits (pos * V) realV temp topK r
    r := r'
    preds := preds.push (pos, tok, conf)
  let sorted := preds.qsort fun a b => a.2.2 > b.2.2
  let k := if stepsLeft ≤ 1 then masked.size
           else min masked.size (max 1 ((masked.size + stepsLeft - 1) / stepsLeft))
  let mut out := x
  for i in [0:k] do
    let (pos, tok, _) := sorted[i]!
    out := out.set! pos tok
  return (out, r)

def sampleMdlm (m : Model) (seqLen steps : Nat) (promptIds : Array Nat := #[])
    (temp : Float := 0.0) (topK : Nat := 50) (seed : UInt64 := 42) : Array Nat := Id.run do
  let cfg := m.cfg
  let mut x := Array.replicate seqLen cfg.maskId
  for i in [0:min promptIds.size seqLen] do x := x.set! i promptIds[i]!
  let mut rng : Rng := { state := if seed == 0 then 1 else seed }
  for step in [0:steps] do
    let mut nMask := 0
    for t in x do if t == cfg.maskId then nMask := nMask + 1
    if nMask == 0 then break
    let tFrac := max 1.0e-3 (nMask.toFloat / seqLen.toFloat)
    let logits := forward m x none none (some (FloatArray.emptyWithCapacity 1 |>.push tFrac))
    let (x', rng') := unmaskStep x logits cfg.vocabSize cfg.realVocabSize cfg.maskId (steps - step) temp topK rng
    x := x'; rng := rng'
  return x

def sampleBlock (m : Model) (numBlocks blockSize stepsPerBlock : Nat) (promptIds : Array Nat := #[])
    (temp : Float := 0.0) (topK : Nat := 50) (seed : UInt64 := 42) : Array Nat := Id.run do
  let cfg := m.cfg
  let totalLen := numBlocks * blockSize
  let mut xClean := Array.replicate totalLen 0
  let mut xNoisy := Array.replicate totalLen cfg.maskId
  let pLen := min promptIds.size totalLen
  let full := (pLen / blockSize) * blockSize
  for i in [0:full] do xClean := xClean.set! i promptIds[i]!
  for i in [0:pLen] do xNoisy := xNoisy.set! i promptIds[i]!
  let mut rng : Rng := { state := if seed == 0 then 1 else seed }
  for blk in [full / blockSize : numBlocks] do
    let b0 := blk * blockSize
    let b1 := (blk + 1) * blockSize
    for step in [0:stepsPerBlock] do
      let mut nMask := 0
      for i in [b0:b1] do if xNoisy[i]! == cfg.maskId then nMask := nMask + 1
      if nMask == 0 then break
      let mut tBlocks := FloatArray.emptyWithCapacity (blk + 1)
      for _ in [0:blk] do tBlocks := tBlocks.push 1.0e-3
      tBlocks := tBlocks.push (max 1.0e-3 (nMask.toFloat / blockSize.toFloat))
      let logits := forward m (xNoisy.extract 0 b1) (some (xClean.extract 0 b1)) (some blockSize) (some tBlocks)
      let mut blkLogits := FloatArray.emptyWithCapacity (blockSize * cfg.vocabSize)
      for i in [b0 * cfg.vocabSize : b1 * cfg.vocabSize] do blkLogits := blkLogits.push (logits.get! i)
      let (blkOut, rng') := unmaskStep (xNoisy.extract b0 b1) blkLogits cfg.vocabSize cfg.realVocabSize
        cfg.maskId (stepsPerBlock - step) temp topK rng
      for j in [0:blockSize] do xNoisy := xNoisy.set! (b0 + j) blkOut[j]!
      rng := rng'
    for j in [0:blockSize] do xClean := xClean.set! (b0 + j) xNoisy[b0 + j]!
  return xClean

-- ============================================================================
-- Part 6: Verification Helpers & CLI
-- ============================================================================

def argmaxRows (logits : FloatArray) (L V : Nat) : Array Nat := Id.run do
  let mut out := Array.mkEmpty L
  for r in [0:L] do
    let base := r * V
    let mut bestIdx := 0
    let mut bestVal := logits.get! base
    for c in [1:V] do
      let v := logits.get! (base + c)
      if v > bestVal then bestVal := v; bestIdx := c
    out := out.push bestIdx
  return out

def maxAbsDiff (a b : FloatArray) : Float := Id.run do
  let mut m := 0.0
  for i in [0:min a.size b.size] do
    let d := Float.abs (a.get! i - b.get! i)
    if d > m then m := d
  return m

def fmtSci (x : Float) : String :=
  if x == 0.0 then "0.0"
  else
    let ax := Float.abs x
    let sign := if x < 0.0 then "-" else ""
    let e := Float.floor (Float.log ax / Float.log 10.0)
    let m := ax / Float.pow 10.0 e
    let eInt : Int := if e < 0.0 then -(Int.ofNat (-e).toUInt64.toNat) else Int.ofNat e.toUInt64.toNat
    s!"{sign}{m}e{eInt}"

def fmtTop5Pos1 (logits : FloatArray) (V : Nat) : String :=
  let xs := (List.range 5).map fun c => toString (logits.get! (V + c))
  "[" ++ String.intercalate ", " xs ++ "]"

def parseCsvNats (s : String) : Array Nat :=
  (s.splitOn ",").foldl (init := #[]) fun acc part =>
    match part.trimAscii.toNat? with
    | some n => acc.push n
    | none => acc

def dumpFlatLogits (logits : FloatArray) : String :=
  let xs := (List.range logits.size).map fun i => fmtSci (logits.get! i)
  "[" ++ String.intercalate ", " xs ++ "]"

def runVerify (model : Model) (refPath : System.FilePath) : IO UInt32 := do
  let raw ← IO.FS.readBinFile refPath
  let j ← match Json.parse raw with
    | .ok v => pure v
    | .error e => throw (IO.userError s!"reference JSON parse error: {e}")
  let getOrFail {α} (name : String) (o : Option α) : IO α :=
    match o with | some v => pure v | none => throw (IO.userError s!"missing '{name}' in {refPath}")
  let xNoisy ← getOrFail "x_noisy" ((j.field? "x_noisy").bind Json.asNatArray?)
  let xClean ← getOrFail "x_clean" ((j.field? "x_clean").bind Json.asNatArray?)
  let blockSize ← getOrFail "block_size" ((j.field? "block_size").bind Json.asNat?)
  let refMdlm ← getOrFail "mdlm_logits_flat" ((j.field? "mdlm_logits_flat").bind Json.asFloatArray?)
  let refBlock ← getOrFail "block_logits_flat" ((j.field? "block_logits_flat").bind Json.asFloatArray?)
  let refMdlmArgmax ← getOrFail "mdlm_argmax" ((j.field? "mdlm_argmax").bind Json.asNatArray?)
  let refBlockArgmax ← getOrFail "block_argmax" ((j.field? "block_argmax").bind Json.asNatArray?)
  let L := xNoisy.size
  let V := model.cfg.vocabSize
  let mdlmLogits := forward model xNoisy none none
  let blockLogits := forward model xNoisy (some xClean) (some blockSize)
  let mdlmArgmax := argmaxRows mdlmLogits L V
  let blockArgmax := argmaxRows blockLogits L V
  let mdlmDiff := maxAbsDiff mdlmLogits refMdlm
  let blockDiff := maxAbsDiff blockLogits refBlock
  let qLabel := if model.cfg.quantMode == 0 then "fp32" else "int8"
  let tol := if model.cfg.quantMode == 0 then 1.0e-4 else 5.0e-2
  IO.println s!"Model: {model.cfg.numLayers}L x {model.cfg.modelDim}D ({model.cfg.numHeads}H x {model.cfg.headDim}), quant={qLabel}"
  IO.println s!"MDLM  pos1 top-5 : {fmtTop5Pos1 mdlmLogits V}"
  IO.println s!"MDLM  argmax     : {mdlmArgmax} (ref: {refMdlmArgmax})"
  IO.println s!"MDLM  max_abs_diff = {fmtSci mdlmDiff}"
  IO.println s!"BLOCK pos1 top-5 : {fmtTop5Pos1 blockLogits V}"
  IO.println s!"BLOCK argmax     : {blockArgmax} (ref: {refBlockArgmax})"
  IO.println s!"BLOCK max_abs_diff = {fmtSci blockDiff}"
  let ok := mdlmDiff < tol && blockDiff < tol && mdlmArgmax == refMdlmArgmax && blockArgmax == refBlockArgmax
  if ok then
    IO.println s!"PASS (tol={fmtSci tol}, argmax exact match)"
    pure 0
  else
    IO.println s!"FAIL (tol={fmtSci tol})"
    pure 1

end DiffusionPicoGPT

open DiffusionPicoGPT in
def main (args : List String) : IO UInt32 := do
  match args with
  | modelPath :: "--verify" :: refPath :: _ =>
    let model ← loadModel modelPath
    runVerify model refPath
  | modelPath :: "--mdlm" :: rest =>
    let model ← loadModel modelPath
    let tokens := match rest with
      | "--tokens" :: s :: _ => parseCsvNats s
      | _ => #[5, 62, 12, 62, 23, 31, 62, 7]
    let logits := forward model tokens none none
    if rest.contains "--dump-logits" then
      IO.println (dumpFlatLogits logits)
    else
      IO.println s!"MDLM  pos1 top-5 : {fmtTop5Pos1 logits model.cfg.vocabSize}"
      IO.println s!"MDLM  argmax     : {argmaxRows logits tokens.size model.cfg.vocabSize}"
    pure 0
  | modelPath :: "--block" :: rest =>
    let model ← loadModel modelPath
    let tokens := #[5, 62, 12, 62, 23, 31, 62, 7]
    let clean  := #[5, 9, 12, 14, 23, 31, 40, 7]
    let logits := forward model tokens (some clean) (some 4)
    if rest.contains "--dump-logits" then
      IO.println (dumpFlatLogits logits)
    else
      IO.println s!"BLOCK pos1 top-5 : {fmtTop5Pos1 logits model.cfg.vocabSize}"
      IO.println s!"BLOCK argmax     : {argmaxRows logits tokens.size model.cfg.vocabSize}"
    pure 0
  | modelPath :: "--sample-mdlm" :: _ =>
    let model ← loadModel modelPath
    let out := sampleMdlm model 8 4 #[5] 0.0 50 42
    IO.println s!"MDLM sample  : {out}"
    pure 0
  | modelPath :: "--sample-block" :: _ =>
    let model ← loadModel modelPath
    let out := sampleBlock model 2 4 4 #[5] 0.0 50 42
    IO.println s!"BLOCK sample : {out}"
    pure 0
  | _ =>
    IO.println "Usage:"
    IO.println "  DiffusionPicoGPT <model.bin> --verify <test_reference.json>"
    IO.println "  DiffusionPicoGPT <model.bin> --mdlm [--tokens 5,62,...] [--dump-logits]"
    IO.println "  DiffusionPicoGPT <model.bin> --block [--dump-logits]"
    IO.println "  DiffusionPicoGPT <model.bin> --sample-mdlm | --sample-block"
    pure 1
