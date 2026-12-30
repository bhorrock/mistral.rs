use super::{DType, Device, Result, Sdpa, SdpaParams, Tensor, F32_TOLERANCE};

const WIDTH: usize = 128;
const GROUPS: usize = 4;
const HALF_TOLERANCE: f32 = 0.002;
pub(crate) const STATE: usize = 11;
pub(crate) const BLOCKS: [usize; 3] = [13, 9, 10];

#[derive(Clone, Copy, Debug)]
pub(crate) enum Layout {
    Full,
    StateOnly,
    StateReadsQuestions,
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn check(
    device: &Device,
    dtype: DType,
    layout: Layout,
    run: impl FnOnce(&Tensor, &Tensor, &Tensor, &SdpaParams) -> Result<Tensor>,
) -> Result<()> {
    let mut owner = vec![0; STATE];
    for (i, len) in BLOCKS.iter().enumerate() {
        owner.extend(std::iter::repeat_n(i + 1, *len));
    }
    let n = owner.len();
    let tensor = |heads: usize, step: usize| {
        let data = (0..n * heads * WIDTH)
            .map(|i| ((i * step) as f32).sin())
            .collect::<Vec<_>>();
        Tensor::from_vec(data, (1, heads, n, WIDTH), &Device::Cpu)
    };
    let (q, k, v) = (tensor(GROUPS, 1)?, tensor(1, 3)?, tensor(1, 7)?);
    let params = SdpaParams {
        n_kv_groups: GROUPS,
        softcap: None,
        softmax_scale: (WIDTH as f32).sqrt().recip(),
        sliding_window: None,
        sinks: None,
    };
    let mask = (0..n * n)
        .map(|i| {
            let (query, key) = (owner[i / n], owner[i % n]);
            let visible = key == 0
                || query == key
                || matches!(layout, Layout::Full)
                || (query == 0 && matches!(layout, Layout::StateReadsQuestions));
            if visible {
                0f32
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect::<Vec<_>>();
    let mask = Tensor::from_vec(mask, (1, 1, n, n), &Device::Cpu)?;
    let expected = Sdpa.run_attention_noflash(&q, &k, &v, Some(&mask), &params, false)?;
    let cast = |x: &Tensor| x.to_device(device)?.to_dtype(dtype);
    let actual = run(&cast(&q)?, &cast(&k)?, &cast(&v)?, &params)?.to_dtype(DType::F32)?;
    let tolerance = if dtype == DType::F16 {
        HALF_TOLERANCE
    } else {
        F32_TOLERANCE
    };
    crate::external_conformance::compare(
        &actual,
        &expected,
        &format!("{layout:?} {device:?} {dtype:?}"),
        tolerance,
    )
}
