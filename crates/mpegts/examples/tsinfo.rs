//! Prints the programs of a transport stream file: tsinfo file.ts
fn main() {
    let path = std::env::args().nth(1).expect("usage: tsinfo file.ts");
    let data = std::fs::read(&path).expect("read");
    let mut d = mpegts::Demux::new();
    d.push(&data);
    println!("{} packets, TS id {:?}, network {:?}, CRC errors {}", d.packets, d.transport_stream_id, d.network_name, d.crc_errors);
    for p in d.programs() {
        println!("{:5} {:30} {:12} type {:#04x} PMT {:#x}{}", p.number, p.label(), p.provider, p.service_type, p.pmt_pid, if p.scrambled { " scrambled" } else { "" });
        for s in &p.streams {
            let pages: Vec<String> = s.teletext.iter().map(|t| format!("{:03x} ({}, type {})", t.page, t.language, t.kind)).collect();
            println!("        PID {:#06x} {:14} {} {}", s.pid, s.kind(), s.language.as_deref().unwrap_or(""), pages.join(", "));
        }
        if let Some(e) = &p.now { println!("        now:  {} {} ({} min)", e.start, e.name, e.duration / 60); }
        if let Some(e) = &p.next { println!("        next: {} {}", e.start, e.name); }
    }
}
