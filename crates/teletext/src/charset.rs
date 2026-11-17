//! Character sets of EN 300 706 clause 15: the Latin G0 set with its national option
//! subsets, the Latin G2 supplementary set and the diacritical marks of packet X/26.

/// Code positions that differ between the national option subsets.
const NATIONAL_POSITIONS: [u8; 13] = [0x23, 0x24, 0x40, 0x5b, 0x5c, 0x5d, 0x5e, 0x5f, 0x60, 0x7b, 0x7c, 0x7d, 0x7e];

/// National option subsets (table 36), in the order of [`NATIONAL_POSITIONS`].
const SUBSETS: [[char; 13]; 13] = [
    ['£', '$', '@', '←', '½', '→', '↑', '#', '—', '¼', '‖', '¾', '÷'], // 0 English
    ['#', '$', '§', 'Ä', 'Ö', 'Ü', '^', '_', '°', 'ä', 'ö', 'ü', 'ß'], // 1 German
    ['#', '¤', 'É', 'Ä', 'Ö', 'Å', 'Ü', '_', 'é', 'ä', 'ö', 'å', 'ü'], // 2 Swedish, Finnish, Hungarian
    ['£', '$', 'é', '°', 'ç', '→', '↑', '#', 'ù', 'à', 'ò', 'è', 'ì'], // 3 Italian
    ['é', 'ï', 'à', 'ë', 'ê', 'ù', 'î', '#', 'è', 'â', 'ô', 'û', 'ç'], // 4 French
    ['ç', '$', '¡', 'á', 'é', 'í', 'ó', 'ú', '¿', 'ü', 'ñ', 'è', 'à'], // 5 Portuguese, Spanish
    ['#', 'ů', 'č', 'ť', 'ž', 'ý', 'í', 'ř', 'é', 'á', 'ě', 'ú', 'š'], // 6 Czech, Slovak
    ['#', 'ń', 'ą', 'Ƶ', 'Ś', 'Ł', 'ć', 'ó', 'ę', 'ż', 'ś', 'ł', 'ź'], // 7 Polish
    ['₺', 'ğ', 'İ', 'Ş', 'Ö', 'Ç', 'Ü', 'Ğ', 'ı', 'ş', 'ö', 'ç', 'ü'], // 8 Turkish
    ['#', 'Ë', 'Č', 'Ć', 'Ž', 'Đ', 'Š', 'ë', 'č', 'ć', 'ž', 'đ', 'š'], // 9 Serbian, Croatian, Slovenian
    ['#', '¤', 'Ţ', 'Â', 'Ş', 'Ă', 'Î', 'ı', 'ţ', 'â', 'ş', 'ă', 'î'], // 10 Rumanian
    ['#', 'õ', 'Š', 'Ä', 'Ö', 'Ž', 'Ü', 'Õ', 'š', 'ä', 'ö', 'ž', 'ü'], // 11 Estonian
    ['#', '$', 'Š', 'ė', 'ę', 'Ž', 'č', 'ū', 'š', 'ą', 'ų', 'ž', 'į'], // 12 Lettish, Lithuanian
];

/// The subset for a character set designation (table 32): `region` is its upper four bits
/// (packets X/28 and M/29; 0 without them), `national` the control bits C12 C13 C14 of the
/// page header. Only the Latin sets are known: the others are shown with the English subset.
pub fn subset(region: u8, national: u8) -> usize {
    match (region, national & 7) {
        (0..=2 | 4, 1) => 1,
        (0..=2, 2) => 2,
        (0..=2, 3) => 3,
        (0..=2, 4) => 4,
        (0 | 2, 5) => 5,
        (0 | 1 | 4, 6) => 6,
        (1, 0) => 7,
        (2 | 6, 6) => 8,
        (3, 5) => 9,
        (3, 7) => 10,
        (4, 2) => 11,
        (4, 3) => 12,
        _ => 0,
    }
}

/// Latin G0 character with a national option subset.
pub fn g0(c: u8, subset: usize) -> char {
    match c {
        0x7f => '■',
        0x20..=0x7e => match NATIONAL_POSITIONS.iter().position(|&p| p == c) {
            Some(i) => SUBSETS[subset.min(SUBSETS.len() - 1)][i],
            None => c as char,
        },
        _ => ' ',
    }
}

/// Latin G0 character without national option (the characters addressed by packet X/26).
pub fn g0_base(c: u8) -> char {
    match c {
        0x24 => '¤',
        0x7f => '■',
        0x20..=0x7e => c as char,
        _ => ' ',
    }
}

/// Latin G2 supplementary set (table 37).
pub fn g2(c: u8) -> char {
    const G2: [char; 96] = [
        ' ', '¡', '¢', '£', '$', '¥', '#', '§', '¤', '‘', '“', '«', '←', '↑', '→', '↓', //
        '°', '±', '²', '³', '×', 'µ', '¶', '·', '÷', '’', '”', '»', '¼', '½', '¾', '¿', //
        ' ', '`', '´', '^', '~', '¯', '˘', '˙', '¨', '.', '˚', '¸', '_', '˝', '˛', 'ˇ', //
        '―', '¹', '®', '©', '™', '♪', '€', '‰', 'α', ' ', ' ', ' ', '⅛', '⅜', '⅝', '⅞', //
        'Ω', 'Æ', 'Đ', 'ª', 'Ħ', ' ', 'Ĳ', 'Ŀ', 'Ł', 'Ø', 'Œ', 'º', 'Þ', 'Ŧ', 'Ŋ', 'ŉ', //
        'ĸ', 'æ', 'đ', 'ð', 'ħ', 'ı', 'ĳ', 'ŀ', 'ł', 'ø', 'œ', 'ß', 'þ', 'ŧ', 'ŋ', '■',
    ];
    match c {
        0x20..=0x7f => G2[(c - 0x20) as usize],
        _ => ' ',
    }
}

/// A letter with the diacritical mark `mark` (the low nibble of column 4 of the G2 set:
/// 1 grave, 2 acute, 3 circumflex, 4 tilde, 5 macron, 6 breve, 7 dot above, 8 diaeresis,
/// 10 ring, 11 cedilla, 13 double acute, 14 ogonek, 15 caron). The letter itself where
/// Unicode has no such combination.
pub fn with_diacritic(base: char, mark: u8) -> char {
    let (from, to) = match mark {
        1 => ("AEIOUaeiou", "ÀÈÌÒÙàèìòù"),
        2 => ("AEIOUYaeiouyCNSZcnszLRlr", "ÁÉÍÓÚÝáéíóúýĆŃŚŹćńśźĹŔĺŕ"),
        3 => ("AEIOUaeiouCGHJSWYcghjswy", "ÂÊÎÔÛâêîôûĈĜĤĴŜŴŶĉĝĥĵŝŵŷ"),
        4 => ("ANOanoIUiu", "ÃÑÕãñõĨŨĩũ"),
        5 => ("AEIOUaeiou", "ĀĒĪŌŪāēīōū"),
        6 => ("AGUagu", "ĂĞŬăğŭ"),
        7 => ("CEGIZcegz", "ĊĖĠİŻċėġż"),
        8 => ("AEIOUYaeiouy", "ÄËÏÖÜŸäëïöüÿ"),
        10 => ("AUau", "ÅŮåů"),
        11 => ("CSTGKLNRcstklnr", "ÇŞŢĢĶĻŅŖçşţķļņŗ"),
        13 => ("OUou", "ŐŰőű"),
        14 => ("AEIUaeiu", "ĄĘĮŲąęįų"),
        15 => ("CDENRSTZcdenrstz", "ČĎĚŇŘŠŤŽčďěňřšťž"),
        _ => return base,
    };
    from.chars().zip(to.chars()).find(|&(f, _)| f == base).map_or(base, |(_, t)| t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn national_subsets() {
        assert_eq!(g0(b'A', 0), 'A');
        assert_eq!(g0(0x23, 0), '£');
        assert_eq!(g0(0x5b, 1), 'Ä');
        assert_eq!(g0(0x7e, 1), 'ß');
        assert_eq!(g0(0x40, 4), 'à');
        assert_eq!(subset(0, 1), 1);
        assert_eq!(subset(0, 7), 0);
        assert_eq!(with_diacritic('e', 8), 'ë');
        assert_eq!(with_diacritic('x', 8), 'x');
        assert_eq!(g2(0x56), '€');
        for (from, to) in (1..16).map(|m| (m, with_diacritic('a', m))) {
            assert!(to.is_alphabetic(), "{from}");
        }
    }
}
