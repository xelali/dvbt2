//! Writes the data cells of the first `n` T2 frames of a capture as cf32 (for comparison with
//! reference test points): cellsdump <iq file> <out> [frames]
use dvbt2::io::{FileSource, SampleSource};
use dvbt2::{DemodConfig, Demodulator};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let frames: u64 = a.get(3).map_or(1, |s| s.parse().unwrap());
    let mut src = FileSource::open(std::path::Path::new(&a[1]), None, None, None, 0.0, None).unwrap();
    let mut demod = Demodulator::new(src.sample_rate(), src.frequency(), DemodConfig::default()).unwrap();
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[2]).unwrap());
    let _ = demod.run(&mut src, &mut |f| {
        if f.frame_no <= frames {
            eprintln!("frame {}: {} cells", f.frame_no, f.cells.len());
            let cells: Vec<num_complex::Complex32> = if std::env::var("BLOCKS").is_ok() {
                // FEC block cells (after time / cell deinterleaving and Q delay) of the first PLP
                let c = &f.post.plps[0];
                let coding = dvbt2::plp::PlpCoding::new(c).unwrap();
                let mut d = dvbt2::plp::PlpDeinterleaver::new(coding, c.num_blocks_max as usize);
                d.frame(&f.post, &f.cells, &[]).unwrap().into_iter().flat_map(|b| b.cells).collect()
            } else {
                f.cells.iter().map(|c| c.value()).collect()
            };
            for c in &cells {
                out.write_all(&c.re.to_le_bytes()).unwrap();
                out.write_all(&c.im.to_le_bytes()).unwrap();
            }
        }
    });
}
