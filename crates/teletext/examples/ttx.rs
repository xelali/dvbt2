//! Teletext of a transport stream file: ttx file.ts [-P service] [-a] [page ...]
//!
//! Lists the teletext streams with their decoding statistics and the pages received, and
//! prints the pages asked for (default: 100) as text; -a prints every page.
use std::collections::BTreeMap;

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut path, mut service, mut all, mut wanted) = (None, None, false, Vec::new());
    while let Some(a) = args.next() {
        match a.as_str() {
            "-P" => service = args.next().and_then(|s| s.parse::<u16>().ok()),
            "-a" => all = true,
            _ if path.is_none() => path = Some(a),
            _ => wanted.push(u16::from_str_radix(&a, 16).expect("page number")),
        }
    }
    let path = path.expect("usage: ttx file.ts [-P service] [-a] [page ...]");
    let data = std::fs::read(&path).expect("read");
    let mut psi = mpegts::Demux::new();
    psi.push(&data);
    if wanted.is_empty() {
        wanted.push(0x100);
    }
    // teletext PIDs (a PID may be shared by services)
    let mut decoders: BTreeMap<u16, (String, teletext::Decoder)> = BTreeMap::new();
    for p in psi.programs() {
        for s in p.streams.iter().filter(|s| s.is_teletext() && service.is_none_or(|n| n == p.number)) {
            let pages: Vec<String> = s.teletext.iter().map(|t| format!("{:03x} {} type {}", t.page, t.language, t.kind)).collect();
            let name = format!("{} ({}), PID {:#06x} [{}]", p.label(), p.number, s.pid, pages.join(", "));
            decoders.entry(s.pid).or_insert((name, teletext::Decoder::new()));
        }
    }
    let mut subtitles: BTreeMap<u16, Vec<String>> = BTreeMap::new();
    for p in data.as_chunks::<188>().0 {
        let pid = u16::from_be_bytes([p[1] & 0x1f, p[2]]);
        if let Some((_, d)) = decoders.get_mut(&pid) {
            let before = d.version();
            d.ts_packet(p);
            // subtitles as they change
            if d.version() != before {
                for &n in &d.pages() {
                    if let Some(pg) = d.page(n, None).filter(|pg| pg.seq > before && pg.flags.subtitle) {
                        let text: Vec<String> = teletext::Screen::render(pg, false).text().into_iter().filter(|l| !l.trim().is_empty()).map(|l| l.trim().to_string()).collect();
                        let log = subtitles.entry(pid).or_default();
                        let line = format!("{n:03x}: {}", text.join(" / "));
                        if log.last() != Some(&line) {
                            log.push(line);
                        }
                    }
                }
            }
        }
    }
    for (pid, (name, d)) in &decoders {
        let st = d.stats();
        println!("== {name}");
        println!(
            "   {} packets, {} pages completed ({} different), errors: {} Hamming, {} parity, {} triplets, {} TS",
            st.packets,
            st.pages,
            d.pages().len(),
            st.hamming_errors,
            st.parity_errors,
            st.triplet_errors,
            st.ts_errors
        );
        let with_subs = d.pages().iter().filter(|&&n| !d.subpages(n).is_empty()).count();
        let enhanced = d.pages().iter().filter(|&&n| d.page(n, None).is_some_and(|p| !p.enhancements.is_empty())).count();
        let linked = d.pages().iter().filter(|&&n| d.page(n, None).is_some_and(|p| p.links.iter().any(Option::is_some))).count();
        println!("   pages with sub-pages {with_subs}, with X/26 enhancements {enhanced}, with linked pages {linked}");
        let list: Vec<String> = d.pages().iter().map(|n| format!("{n:03x}")).collect();
        println!("   pages: {}", list.join(" "));
        if let Some(s) = subtitles.get(pid) {
            println!("   subtitles ({} changes):", s.len());
            for l in s.iter().take(12) {
                println!("     {l}");
            }
        }
        let pages = if all { d.pages() } else { wanted.clone() };
        for n in pages {
            let Some(p) = d.page(n, None) else {
                println!("-- page {n:03x}: not received");
                continue;
            };
            let links: Vec<String> = p.links.iter().map(|l| l.map_or("-".into(), |l| format!("{:03x}", l.0))).collect();
            println!(
                "-- page {n:03x} sub-code {:04x} (sub-pages {:x?}) national {} region {} links {} flags {:?}",
                p.subcode,
                d.subpages(n),
                p.national,
                p.region,
                links.join(" "),
                p.flags
            );
            for l in d.screen(n, None, true).text() {
                println!("   |{l}");
            }
        }
    }
}
