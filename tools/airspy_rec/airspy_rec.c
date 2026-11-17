/*
 * Airspy (R2 / Mini) I/Q recorder for offline decoding with dvbt2-decode.
 *
 * Captures into a pre-allocated RAM buffer (no disk or page allocation stalls while the
 * USB stream runs), then writes interleaved int16 I/Q (cs16) and a <file>.txt sidecar.
 * Lost samples reported by libairspy are counted and written to the sidecar.
 *
 * Build: cc -O2 -o airspy_rec airspy_rec.c -I<libairspy/src> <libairspy objects> -lusb-1.0 -lpthread -lm
 */
#include <airspy.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int16_t* buf;
static size_t total, got;
static volatile uint64_t dropped;
static volatile int stop;

static int rx(airspy_transfer_t* t)
{
    dropped += t->dropped_samples;
    size_t n = t->sample_count;
    if (got + n > total) n = total - got;
    memcpy(buf + 2 * got, t->samples, n * 4);
    got += n;
    return got >= total ? -1 : 0;
}

static void usage(const char* name)
{
    fprintf(stderr,
            "Usage: %s -o <file> [-t seconds] [-f Hz] [-r rate] [-g gain]\n"
            "  -g sN   sensitivity gain N (0-21), lN linearity gain N (0-21, default l15),\n"
            "          mLNA,MIX,VGA manual stage gains (0-15 each), agc (LNA and mixer AGC)\n"
            "  -r      sample rate (default 10000000, R2: 10e6 or 2.5e6)\n"
            "  -b      enable the bias tee (antenna / LNA power)\n",
            name);
    exit(1);
}

#define CHECK(x) do { int e_ = (x); if (e_ != AIRSPY_SUCCESS) { \
    fprintf(stderr, "%s: %s\n", #x, airspy_error_name((enum airspy_error)e_)); return 1; } } while (0)

int main(int argc, char** argv)
{
    const char* out = NULL;
    double secs = 20;
    uint32_t freq = 530000000, rate = 10000000;
    const char* gain = "l15";
    int bias = 0, c;
    while ((c = getopt(argc, argv, "o:t:f:r:g:b")) != -1) {
        switch (c) {
        case 'o': out = optarg; break;
        case 't': secs = atof(optarg); break;
        case 'f': freq = (uint32_t)atof(optarg); break;
        case 'r': rate = (uint32_t)atof(optarg); break;
        case 'g': gain = optarg; break;
        case 'b': bias = 1; break;
        default: usage(argv[0]);
        }
    }
    if (!out) usage(argv[0]);

    total = (size_t)(secs * rate);
    buf = malloc(total * 4);
    if (!buf) { perror("malloc"); return 1; }
    memset(buf, 0, total * 4);          /* touch the pages now */

    struct airspy_device* dev;
    CHECK(airspy_init());
    CHECK(airspy_open(&dev));
    airspy_read_partid_serialno_t id;
    char ver[128] = "";
    airspy_board_partid_serialno_read(dev, &id);
    airspy_version_string_read(dev, ver, sizeof ver - 1);
    CHECK(airspy_set_sample_type(dev, AIRSPY_SAMPLE_INT16_IQ));
    CHECK(airspy_set_samplerate(dev, rate));
    CHECK(airspy_set_rf_bias(dev, bias));
    CHECK(airspy_set_freq(dev, freq));
    if (gain[0] == 's') CHECK(airspy_set_sensitivity_gain(dev, atoi(gain + 1)));
    else if (gain[0] == 'l') CHECK(airspy_set_linearity_gain(dev, atoi(gain + 1)));
    else if (gain[0] == 'm') {
        int l = 0, m = 0, v = 0;
        sscanf(gain + 1, "%d,%d,%d", &l, &m, &v);
        CHECK(airspy_set_lna_agc(dev, 0));
        CHECK(airspy_set_mixer_agc(dev, 0));
        CHECK(airspy_set_lna_gain(dev, l));
        CHECK(airspy_set_mixer_gain(dev, m));
        CHECK(airspy_set_vga_gain(dev, v));
    } else if (!strcmp(gain, "agc")) {
        CHECK(airspy_set_lna_agc(dev, 1));
        CHECK(airspy_set_mixer_agc(dev, 1));
    } else usage(argv[0]);

    /* discard the first 0.25 s (tuner and filters settling) */
    size_t want = total;
    total = rate / 4;
    got = 0;
    CHECK(airspy_start_rx(dev, rx, NULL));
    while (airspy_is_streaming(dev) == AIRSPY_TRUE && got < total) usleep(10000);
    airspy_stop_rx(dev);
    total = want;
    got = 0;
    dropped = 0;
    fprintf(stderr, "Recording %.1f s at %u Hz, %.2f MS/s, gain %s -> %s\n", secs, freq, rate / 1e6, gain, out);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    CHECK(airspy_start_rx(dev, rx, NULL));
    while (airspy_is_streaming(dev) == AIRSPY_TRUE && got < total) usleep(10000);
    airspy_stop_rx(dev);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    airspy_close(dev);
    airspy_exit();
    double wall = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    fprintf(stderr, "%zu samples (%.2f s) in %.2f s wall, dropped %llu\n", got, (double)got / rate, wall,
            (unsigned long long)dropped);

    FILE* f = fopen(out, "wb");
    if (!f || fwrite(buf, 4, got, f) != got) { perror(out); return 1; }
    fclose(f);
    char meta[4096];
    snprintf(meta, sizeof meta, "%s.txt", out);
    f = fopen(meta, "w");
    time_t now = time(NULL);
    char date[64];
    strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%S", localtime(&now));
    fprintf(f, "format=cs16\nsample_rate=%u\nfrequency=%u\ngain_mode=%s\nbias_tee=%d\nsamples=%zu\n"
               "dropped=%llu\ndate=%s\ndevice=Airspy %s serial %08X%08X\n",
            rate, freq, gain, bias, got, (unsigned long long)dropped, date, ver, id.serial_no[2], id.serial_no[3]);
    fclose(f);
    return 0;
}
