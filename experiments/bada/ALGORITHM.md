# Frozen BADA Gen57

Canonical genome: `results/genome.json`, ID `4dfccdc7776d9c644eac`, generation 57. This is a specialization of `evolve/genome.cuh`, not a new search. The source audit records the original artifacts and snapshot hashes. The evaluator was compiled for SM70 with `-fmad=false`; the fused kernel uses the same setting. All active scalar coefficients below are FP32 constants. Reductions use double precision with the original descending shuffle tree.

## Momentum

For a one-based global update number t, decode Q4_0 momentum. When t is divisible by 120, use zero old momentum; retain statistic and global bias corrections. Set `m = beta1*old + (1-beta1)*g`, `mhat = m / float(1-pow(double(beta1),t))`, and `previous = old / float(1-pow(double(beta1),t-1))` for t>1, else zero. Defaults are beta1=0.9, beta2=0.999, epsilon=1e-8. Both mhat and the current group observation use prequant momentum. Error feedback is disabled.

Encode each contiguous 32-element momentum block as 18 bytes: two little-endian FP16 scale bytes followed by 16 packed bytes. Select the first largest-absolute-value element in increasing index order. Let d=that signed value/(-8), inv=1/d (zero at d=0). The code is `clip(int(m*inv + 8 + 0.5),0,15)`, where int truncates toward zero. Store the low nibble of element j and high nibble of element j+16 together. Store d rounded to FP16, but compute codes with unrounded d. Decode `FP16(d)*(code-8)`. Genome rounding=2 does not dither this codec.

## Group statistic

Each contiguous group has up to eight active elements. Use the actual active count for a tail; momentum blocks are zero padded. `X = float(sum(double(g)*g)/count)` and `M = float(sum(double(mhat)*mhat)/count)`. The update is `raw = beta2*decode(Vold) + (1-beta2)*(0.5*(X+M))`. No EMA compensation is present. Current reconstruction uses raw before storage: `Vhat = raw / float(1-pow(double(beta2),t))`.

Each statistic occupies two little-endian FP16 bytes, decoded as stored/65536. Before storing, add `(random(group,t,stream)-0.5)*max(abs(raw)*2^-10,2^-40)`. Multiply by 65536, clamp to [0,65504], round to nearest-even FP16. A positive dithered value rounding to zero is stored as the smallest positive FP16 subnormal. Saturation is inherited from the evaluator; no claim of an unbounded dynamic range is made.

Random is deterministic, with uint32 wraparound: `h=group+t*2654435761+991+104729*stream+19*2246822519`; then `h=(h^(h>>16))*0x7feb352d`, `h=(h^(h>>15))*0x846ca68b`, `h=h^(h>>16)`. Return `float(h>>8)/16777216`. The singleton evaluator and production tensor API use stream=0. Batched evaluator replicas use their model ordinal, so their dither differs even when initialization seeds match. The uint32 step wraps after 2^32 updates. The QAT graph parameter representation limits exact step indices to less than 2^24 and checks this bound.

## Variance reconstruction

Innovation `i=(g-previous)^2`; surprise `s=i/(X+previous^2+1e-20)`. Feature IDs [1,1,3,6] and power indices [1,4,5,3] select [i^0.5, i^1.5, (mhat^2)^2, s^1]. The general evaluator power table is [0.25,0.5,0.75,1,1.5,2]. All powers use `powf(max(feature,0),power)`, including powers 0.5 and 1.

For features, N(f)=f/float(mean(f)) when that FP32 mean exceeds 1e-30, else 1. The means accumulate FP32 feature values in double. In increasing feature order, start with the sequential FP32 expression `1-0.103085-0.015412-0.011523-0.008956`, then add the four normalized features times those weights. Call the result R.

`a=min(1.204726,Vhat/(M+1e-30))`; residual=`max(0,Vhat-a*M)`; `v0=a*mhat*mhat+residual*R`, preserving the stated multiplication and addition order. For spread, ratio=`Vhat>1e-30 ? v0/Vhat : 0`, powered=`powf(max(ratio,1e-12),1.009257)`. Normalize powered by its group FP32 mean when the mean exceeds 1e-30, else use zero. Then `den=Vhat*normalized_powered`, followed by `den=(1-0.000057)*den+0.000057*Vhat`.

## Update and inactive modules

`u=mhat/(sqrtf(max(den,0))+eps)`; `w=w*(1-lr*wd)-lr*u`. Weight decay is decoupled. Current-gradient mixing, correction, RMS normalization, adaptive gate, partitioning, dense second moment, radius scheduling, and residual feedback are all disabled. Gate=1; direction=0; scalar=1; pre=1; stat_pre=1; shape=18; statfmt=1; mfmt=6; method=6. Every inactive parameter is retained in the canonical JSON; restart_period=120 is active despite gate=0. LR, weight decay, betas, epsilon and gradient clipping are supplied by the existing training callback. Exact recorded reproduction uses lr=0.01 and wd=0.01; language-model comparisons explicitly record their own hyperparameters.

Production guards replace nonfinite gradients with zero and apply configured element clipping before the above update. A 32-element block whose finite gradients overflow their squared energy or whose next momentum exceeds the Q4_0 FP16 scale range (absolute m>524032) is left unchanged. A nonfinite weight result is not written. These guards extend behavior outside the frozen evaluator's valid numerical range; they are not a different fit to the training proxy. Checkpoints reject nonfinite decoded state. NaN weights are not silently repaired.

## Layout and accounting

For a tensor of n>0 active parameters, momentum bytes=`18*ceil(n/32)`, statistic bytes=`2*ceil(n/8)`. The nominal complete-block budget is `18*8/32 + 2*8/8 = 6.5 bpw`. Actual packed bpw is `8*(momentum_bytes+statistic_bytes)/n`; tail cost is packed bytes minus `6.5*n/8`. For 4832 storage slots the values are 2718+1208=3926 bytes. The original proxy has 4810 real model parameters and 22 model padding slots, hence 6.52972973 bpw per real parameter even though packed tail padding is zero. Original experiment metadata is Config 316 B plus step/count 16 B = 332 B, separate from state.

Production specializes the genome in code and does not store the research Config per tensor. CPU reference scratch is bounded to 32 elements. CUDA keeps decoded values in registers and uses one fused launch for unpack, momentum update, statistic update, reconstruction, parameter update and repack. CUDA state lives in two I8 storage tensors allocated in one backend buffer; it has no persistent host mirror. Save/load materializes a temporary packed host copy. The generic lowbit loader additionally decodes momentum into a temporary FP32 vector to validate finiteness; it releases this vector before training resumes. This is not persistent optimizer state. The QAT checkpoint path validates bounded file chunks. Buffer size, host packed capacity and tracked tensor metadata are available from `ggml_opt_lowbit_get_memory`. Buffer alignment and CUDA allocation deltas must be reported separately; CUDA context, model/master weights, gradients and training workspace do not count toward packed-state bpw but do count toward peak VRAM.

The lowbit checkpoint format has a new magic identifying Gen57; old draft checkpoints are rejected. It records optimizer mode, global step, tensor count, beta1/beta2/epsilon/clipping, tensor names, shapes, logical counts, packed byte counts and both packed arrays. LR and weight decay belong to the external schedule and must be restored by the caller. Weights are saved separately. QAT uses its existing GGUF model/master/state checkpoint and records BADA identity and layout settings.

## Metric definitions

The original proxy is a 64-input, 64-hidden ReLU model with 10 outputs, 4810 parameters padded to 4832, batch64. Classification reports cross-entropy; regression reports MSE. Step AUC is `trapz(train_loss, dx=12)/steps`, including the initial loss. It is not step latency. The reference optimizer is evaluator method=2 FP32 AdamW with defaults beta1=0.9, beta2=0.999, LR=0.01, wd=0.01, epsilon=1e-8. Match Val interpolates validation loss at the first observed crossing of that AdamW run's endpoint training loss; no crossing is censored (null). Final Val is endpoint validation loss. Neither metric is accuracy. Four-replica promotion averages curves before this calculation and has a different target from the singleton. The published 0.04723/0.8715/0.8803 correspond to singleton hetero/data901/init71, 2160 steps.

Original event latency 47.232 us is the singleton optimizer phase, excluding instrumentation for per-CTA cycle counts. It excludes model forward/backward and data I/O. CUDA replay latency with a host transfer and event per step is a separate scope from consecutive device-only launches; compare only matching scopes. Full language-model metrics are supervised validation NLL/accuracy from the existing SFT evaluator, input and supervised tokens/s from the engine, and sampled total GPU memory use. An independent proxy or open-loop gradient replay is not a substitute for that benchmark.

## Baseline semantics

The integrated INT8 control uses this project's existing dense Q8_0 AdamW kernel: both moments have signed FP16 block scales,32 codes per block, and the second-moment update is floored at8e-6 before storage. It therefore uses17bpw on complete blocks and is not interchangeable with other libraries'8-bit optimizers. The fixed v floor materially changes early effective step sizes relative to FP32 AdamW, which is one reason to report equal-hyperparameter and independently tuned LR results separately. No baseline rule is silently retuned in the shared-LR comparison.

The original9bpw BADA uses Q8_0 momentum and a scaled FP16 G32 statistic, the Reliability reconstruction and group RMS normalization. Its checkpoint/master state remains on CPU in the QAT control path; transfers and host computation are included in end-to-end timing. This control is retained solely to compare against the previous BADA implementation and is not a separate BARAM development path.
