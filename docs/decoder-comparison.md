# Decoder Comparison

![Failed FEC blocks against added noise and maximum Doppler frequency.](images/performance.svg)

*Failed FEC block ratio: (a, b) additive noise; (c) time-varying multipath echo ([tools/plot_benchmarks.py](../tools/plot_benchmarks.py)).*

Comparison of `dvbt2` 0.1.0 against [DecDVB-T](https://github.com/CasualArclamp/DecDVB-T) 0.5.2 and [OnAir](https://github.com/adswill/OnAir) 4.2.0 on an Intel Core Ultra 7 270K Plus (24 cores, Linux). 

## Setup and metrics

> For copyright reasons, the off-air broadcast recordings used in these tests cannot be shared; you can record local signals with an SDR for your own tests.

Off-air test recordings use 32K FFT, 1/8 guard interval, pilot pattern PP2, rotated 256-QAM, and rate-3/5 LDPC (mostly 20 s at 10 MS/s). `dvbt2` runs via `dvbt2-decode` and DecDVB-T via `decdvbt decode`. Because OnAir lacks a batch file-to-file CLI, its DVB-T2 receiver is driven by a minimal headless wrapper on the CPU path with queued frame decoding so no frames are dropped.

- **Packets:** 188-byte MPEG-TS packets with valid sync byte (`0x47`) and  `TEI = 0`.

- **Common packets:** Byte-identical packets emitted by all three decoders.

- **Failed / processed blocks:** FEC block counts reported by each decoder (late sync or lock loss reduces total blocks processed).

- **Wall / CPU time:** Elapsed real time and cumulative time across all threads.

## Speed, CPU, and memory

Median across six clean 20 s recordings (23.5–25.9 dB MER) on an idle system:

| Decoder | Wall time (s) | CPU time (s) | Peak memory (MiB) |
| --- | ---: | ---: | ---: |
| **dvbt2** | **3.0** | 27.6 | 340 |
| DecDVB-T | 6.2 | **9.4** | **194** |
| OnAir | 7.9 | 58.3 | 316 |

`dvbt2` parallelizes across cores to reach 6.6× real-time throughput. Near the decoding threshold (e.g. a 17.3 dB MER recording), additional LDPC iterations increase `dvbt2` usage to 3.8 s wall time and 56 s CPU time.

## Off-air recordings

Packet recovery summed across 37 recordings by reception condition:

| Group | Recordings | dvbt2 | DecDVB-T | OnAir | Common packets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean signals | 6 | 2,298,885 | 2,256,573 | 2,264,148 | 2,245,343 |
| Low gain | 5 | 1,546,232 | 553,879 | 1,277,100 | 553,826 |
| Very weak signals | 10 | 0 | 0 | 0 | 0 |
| Static reference inputs | 2 | 1,156,491 | 1,147,089 | 1,142,387 | 1,142,387 |
| Amplified input | 1 | 385,498 | 247,593 | 358,321 | 247,593 |
| Short scans | 6 | 28,206 | 18,803 | 18,803 | 18,803 |
| Input gaps / gain changes | 7 | 2,317,137 | 911,705 | 2,034,338 | 884,091 |
| **Total** | **37** | **7,732,449** | 5,135,642 | 7,095,097 | 5,092,043 |

Every packet emitted by OnAir, and all but one emitted by DecDVB-T, appear byte-for-byte in `dvbt2`'s output. The largest gaps occur on low-gain recordings and recordings with sample discontinuities or gain steps, where DecDVB-T loses lock.

## Added AWGN

Two clean 10 s recordings degraded with synthetic AWGN via [tools/addnoise.py](../tools/addnoise.py) (setting specifies in-channel signal to added noise power; intrinsic recording noise remains). Entries list `failed / processed` FEC blocks:

| Input | Setting (dB) | dvbt2 | DecDVB-T | OnAir |
| --- | ---: | --- | --- | --- |
| A | 20 | 327 / 7503 | 1152 / 1152 | 6591 / 7320 |
| A | 21 | 0 / 7503 | 1152 / 1152 | 607 / 6588 |
| A | 22 | 0 / 7503 | 3125 / 7137 | 0 / 6954 |
| A | 23 | 0 / 7503 | 2 / 7137 | 0 / 7320 |
| A | 24–27 | 0 / 7503 | 0 / 7137 | 0 / 7320 |
| B | 20 | 7503 / 7503 | 1152 / 1152 | 6954 / 6954 |
| B | 21 | 7501 / 7503 | 1152 / 1152 | 6954 / 6954 |
| B | 22 | 632 / 7503 | 1152 / 1152 | 7137 / 7137 |
| B | 23 | 0 / 7503 | 1152 / 1152 | 4714 / 6771 |
| B | 24 | 0 / 7503 | 1152 / 1152 | 453 / 6588 |
| B | 25 | 0 / 7503 | 3651 / 3717 | 0 / 7137 |
| B | 26 | 0 / 7503 | 3391 / 7137 | 0 / 7137 |
| B | 27 | 0 / 7503 | 230 / 7137 | 0 / 7320 |

`dvbt2` reaches error-free decoding at 1–2 dB lower SNR than OnAir and >3 dB lower than DecDVB-T.

## Doppler and multipath

An 8 s clean recording passed through a two-path channel ([tools/movingchannel.py](../tools/movingchannel.py)) with a −3 dB echo at 2 µs delay (static at 0 Hz; Rayleigh fading at nonzero Doppler):

| Max Doppler | dvbt2 | DecDVB-T | OnAir |
| --- | --- | --- | --- |
| 0 Hz (static echo) | 0 / 6039 | 0 / 5673 | 0 / 6039 |
| 10 Hz | 0 / 6039 | 1602 / 5673 | 4000 / 5673 |
| 20 Hz | 885 / 6039 | 3366 / 5160 | 6039 / 6039 |
| 40 Hz | 5978 / 6039 | 1056 / 1056 | 5673 / 5673 |

At 20 Hz Doppler, `dvbt2` loses 15% of blocks versus 65% for DecDVB-T and 100% for OnAir. At 40 Hz, all three fail because 32K/PP2 repeats scattered pilots on a given carrier only once every 8 ms.

## DVB-T2 V&V reference streams

The 80 official verification and validation (V&V) streams define 274 single-PLP reference transport streams ([tools/vvcheck.py](../tools/vvcheck.py)). A case matches if every emitted packet occurs identically in the reference stream:

| Decoder | Cases with output / 274 | Matching cases / 274 | Streams with all PLPs matching / 80 |
| --- | ---: | ---: | ---: |
| **dvbt2** | 274 | **274** | **80** |
| OnAir | 156 | 28 | 28 |
| DecDVB-T | 17 | 16 | 16 |

Repeating each short V&V I/Q sequence 4× to accommodate slower acquisition raises DecDVB-T to 19 matching cases and leaves OnAir unchanged.
