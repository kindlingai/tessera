//! Trellis form names, parsed for GPU decoders.

/// Parses `trellis_k{2,3,4}[_{mul1,pmcgx}]` for legacy GPU decoders.
pub fn parse_form(name: &str) -> Option<(u32, u32)> {
    let (k2, book) = parse_form_half(name)?;
    (k2 % 2 == 0 && book <= 2).then_some((k2 / 2, book))
}

/// Book 4 of `parse_form_half`: mul1-f16.
pub const MUL1_F16_BOOK: u32 = 4;

/// Parses `trellis_kK[_{mul1,pmcgx,pmul1x_f16,mul1_f16}]` as `(2*k, book)`.
pub fn parse_form_half(name: &str) -> Option<(u32, u32)> {
    let rest = name.strip_prefix("trellis_k")?;
    let books = [
        ("_mul1_f16", MUL1_F16_BOOK),
        ("_pmul1x_f16", 3),
        ("_pmcgx", 2),
        ("_mul1", 1),
    ];
    let (k, book) = books
        .into_iter()
        .find_map(|(s, b)| rest.strip_suffix(s).map(|k| (k, b)))
        .unwrap_or((rest, 0));
    let widths = [
        ("1p5", 3),
        ("2", 4),
        ("2p5", 5),
        ("3", 6),
        ("4", 8),
        ("5", 10),
        ("6", 12),
    ];
    let fits = |v: u32| match book {
        MUL1_F16_BOOK => v.is_multiple_of(2),
        2 | 3 => v <= 8,
        _ => v.is_multiple_of(2) && v <= 8,
    };
    let k2 = widths
        .into_iter()
        .find_map(|(s, v)| (s == k && fits(v)).then_some(v))?;
    Some((k2, book))
}

/// Parses `trellis_mix[_{mul1,pmcgx}]` for legacy GPU decoders.
pub fn parse_mix_form(name: &str) -> Option<u32> {
    match name.strip_prefix("trellis_mix")? {
        "" => Some(0),
        "_mul1" => Some(1),
        "_pmcgx" => Some(2),
        _ => None,
    }
}
