//! Exact conversion of unsigned wire decimals without rounding to an instrument grid.

pub(crate) fn decimal_parts(value: &str) -> Option<(&str, &str)> {
    let (whole, fraction) = match value.split_once('.') {
        Some((_, "")) => return None,
        Some(parts) => parts,
        None => (value, ""),
    };
    if whole.is_empty()
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((whole, fraction.trim_end_matches('0')))
}

pub(crate) fn scaled_integer(whole: &str, fraction: &str, places: u32) -> Option<u128> {
    let padding = places.checked_sub(u32::try_from(fraction.len()).ok()?)?;
    let whole = whole
        .parse::<u128>()
        .ok()?
        .checked_mul(10_u128.checked_pow(places)?)?;
    let fraction = if fraction.is_empty() {
        0
    } else {
        fraction
            .parse::<u128>()
            .ok()?
            .checked_mul(10_u128.checked_pow(padding)?)?
    };
    whole.checked_add(fraction)
}
