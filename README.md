# dvbt2

![System Block Diagram](docs/images/dvbt2_receiver_block_diagram.svg)

`dvbt2` is a software DVB-T2 (ETSI EN 302 755) demodulator and decoder that converts complex baseband I/Q samples into an MPEG transport stream (MPEG-TS). It includes a hardware-independent Rust library (`dvbt2`), a command-line decoder (`dvbt2-decode`), and a graphical receiver (`dvbt2-gui`).

- **Standard support:** T2-Base and T2-Lite profiles, SISO and MISO modes, and QPSK through 256-QAM constellations.
- **I/Q and stream I/O:** Reads `cs16`, `cf32`, or `cu8` samples from files, standard input, or `airspy_tcp`; writes MPEG-TS to files or UDP.
- **Graphical receiver:** Live video/audio playback (`libmpv`), service list, tuning controls, spectrum and constellation views, and Teletext/subtitle rendering (`teletext` crate, presentation level 1.5).

## Performance

The receiver schedules mixing, resampling and the FFT for each data symbol as its samples arrive. The worker pool prioritizes these jobs and equalization over decoding earlier frames. The FFT uses `rustfft` on x86_64 and a four-step transform on other architectures. The decoder uses packed cells and 8-bit LDPC messages.

The following file benchmarks include startup time for a 20 s recording at 10 MS/s (32K FFT, 256-QAM, rate 3/5).

| Processor | Strong signal (25 dB MER) | Near threshold (18 dB MER) |
| --- | ---: | ---: |
| Core Ultra 7 270K Plus (24 cores) | 1.0 s | 1.8 s |
| Core Ultra 7 270K Plus (one core) | 7.8 s | Unmeasured |
| RK3572 (8 cores) | 16.2 s | Slower than real time |

The RK3572 kept up with playback down to about 22.5 dB MER in this mode. Weaker signals required more LDPC iterations. Live input on this board has yet to be tested.

With the default high effort setting, the decoder retries failed blocks with 16-bit LDPC after the 8-bit pass. It skips this step for large frames where every block failed. In a simulated two-path channel at 20 Hz Doppler, retries reduced failures from 1,219 to 888 out of 6,039 blocks. CPU time increased by about 50% in that test and can double near threshold.

### Original benchmark

The following results and the linked comparison predate these changes. The original decoder was evaluated on an Intel Core Ultra 7 270K Plus (24 cores) against two open-source DVB-T2 receivers across a 20 s clean 8 MHz 256-QAM recording (23.5–25.9 dB MER), 37 off-air recordings, and the 80 official DVB-T2 V&V reference streams:

| Decoder | Decode time (20 s input) | CPU time | TS packets (37 recordings) | V&V streams decoded |
| --- | ---: | ---: | ---: | ---: |
| **dvbt2 (this work)** | **3.0 s** | 27.6 s | **7,732,449** | **80 / 80** |
| DecDVB-T 0.5.2 | 6.2 s | **9.4 s** | 5,135,642 | 16 / 80 |
| OnAir 4.2.0 | 7.9 s | 58.3 s | 7,095,097 | 28 / 80 |

The original decoder also achieved a 1–3 dB lower SNR threshold in AWGN and higher Doppler tolerance. Full methodology and results are in [Decoder comparison](docs/decoder-comparison.md).

## Build and CLI usage

Requires Rust 1.88 or newer. By default, builds use the target's baseline CPU instruction set (see [.cargo/config.toml](.cargo/config.toml)):

```sh
cargo build --release
./target/release/dvbt2-decode -F cs16 -r 10000000 -b 8 -o output.ts input.cs16
```

- `-F <cs16|cf32|cu8>`: input sample format.
- `-r <Hz>` / `-b <MHz>` / `-f <Hz>`: sample rate, channel bandwidth, and optional RF center frequency.
- `-`: read I/Q samples from `stdin` for real-time SDR piping.
- `-u 127.0.0.1:7654`: stream MPEG-TS over UDP (e.g. `udp://@:7654` in VLC) instead of `-o`.
- `-p <ID>`: select a physical layer pipe (PLP); defaults to the first data PLP.
- `-v`: print decoding progress; `--help` lists all options.

## Graphical receiver

Requires `libmpv` (`apt install libmpv-dev` on Debian/Ubuntu) and Rust 1.95+:

```sh
cargo build --release -p dvbt2-gui

# Connect to an Airspy server (tools/airspy_tcp.c) at 570 MHz:
./target/release/dvbt2-gui -f 570 host:5600

# Play a recorded I/Q file:
./target/release/dvbt2-gui -r 10000000 input.cs16
```

Press `T` (or click `Teletext`, or pass `-t PAGE` at startup) to overlay Teletext pages; navigate by page number, arrow keys, or colored links. The `Subtitles` button overlays Teletext subtitles. To inspect Teletext from a `.ts` file directly:

```sh
cargo run --release -p teletext --example ttx -- file.ts
```

## Library

The `dvbt2` crate exposes `Demodulator`, `PushDemodulator` (incremental callback API), and `PlpDecoder` without hardware or GUI dependencies. Synthetic signal generation and decoding examples are in [examples/](examples/).

If you read `FrameCells` directly, use `frame.cells[i].value()` and `frame.cells[i].csi()` for the equalized sample and channel state. Each `Cell` packs both into four bytes. The `origin` field now uses `Arc<Vec<u32>>`.

```sh
cargo doc --no-deps -p dvbt2 --all-features --open
cargo test --release
```

## Limitations

- **Single PLP per instance:** Common and data PLPs are not merged automatically when a service is split across both.
- **MPEG-TS output only:** GSE/GCS streams and in-band signalling are not decoded.

## License and acknowledgments

Distributed under the [GPL-3.0-or-later](LICENSE) license. Lookup tables in `src/tables/` are generated from ETSI EN 302 755 V1.4.1 by [tools/gen_tables.py](tools/gen_tables.py).

[sdr_receiver_dvb_t2](https://github.com/Oleg-Malyutin/sdr_receiver_dvb_t2) by Oleg Malyutin served as a reference during development.
