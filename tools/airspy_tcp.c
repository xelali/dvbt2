/*
 * Airspy (R2 / Mini) I/Q server: streams interleaved int16 I/Q (cs16) to one TCP client.
 *
 *   airspy_tcp [-p port] [-f Hz] [-r rate] [-g gain] [-b]
 *
 * The USB callback only copies into a RAM ring buffer (it never blocks); a writer thread
 * sends the buffer to the client. On connect the server sends one text line
 *   "AIRSPY cs16 rate=<Hz> freq=<Hz>\n"
 * followed by the samples. The client may send text commands, one per line:
 *   f <Hz>          tune
 *   g sN | lN | mLNA,MIX,VGA | agc    gain (as airspy_rec)
 *   b 0|1           bias tee
 * Every command is answered on stderr of the server only; the sample stream is not
 * interrupted (a retune shows up as a short transient). Overflows are reported on stderr.
 *
 * Build: cc -O2 -o airspy_tcp airspy_tcp.c <libairspy/src>/{airspy,iqconverter_float,iqconverter_int16}.c
 *        -I<libairspy/src> -lusb-1.0 -lpthread -lm
 */
#include <airspy.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define RING (256u << 20) /* bytes: about 6.7 s at 10 MS/s */

static uint8_t* ring;
static volatile uint64_t head, tail; /* bytes written by USB / sent to the client */
static volatile uint64_t dropped, overflow;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static struct airspy_device* dev;

static int rx(airspy_transfer_t* t)
{
    dropped += t->dropped_samples;
    size_t n = (size_t)t->sample_count * 4;
    if (head + n - tail > RING) {
        overflow += n / 4;
        return 0;
    }
    size_t at = head % RING, first = n < RING - at ? n : RING - at;
    memcpy(ring + at, t->samples, first);
    memcpy(ring, (uint8_t*)t->samples + first, n - first);
    pthread_mutex_lock(&mu);
    head += n;
    pthread_cond_signal(&cv);
    pthread_mutex_unlock(&mu);
    return 0;
}

static int set_gain(const char* g)
{
    int r = AIRSPY_SUCCESS;
    if (g[0] == 's') r = airspy_set_sensitivity_gain(dev, atoi(g + 1));
    else if (g[0] == 'l') r = airspy_set_linearity_gain(dev, atoi(g + 1));
    else if (g[0] == 'm') {
        int l = 0, m = 0, v = 0;
        sscanf(g + 1, "%d,%d,%d", &l, &m, &v);
        airspy_set_lna_agc(dev, 0);
        airspy_set_mixer_agc(dev, 0);
        r = airspy_set_lna_gain(dev, l) | airspy_set_mixer_gain(dev, m) | airspy_set_vga_gain(dev, v);
    } else if (!strncmp(g, "agc", 3)) r = airspy_set_lna_agc(dev, 1) | airspy_set_mixer_agc(dev, 1);
    else return -1;
    return r;
}

/* reads commands from the client until it disconnects */
static void* control(void* arg)
{
    int fd = *(int*)arg;
    FILE* in = fdopen(dup(fd), "r");
    char line[256];
    while (in && fgets(line, sizeof line, in)) {
        line[strcspn(line, "\r\n")] = 0;
        int r = -1;
        if (line[0] == 'f') r = airspy_set_freq(dev, (uint32_t)atof(line + 1));
        else if (line[0] == 'g') r = set_gain(line + 2);
        else if (line[0] == 'b') r = airspy_set_rf_bias(dev, atoi(line + 1));
        fprintf(stderr, "command '%s': %s\n", line, r == AIRSPY_SUCCESS ? "ok" : "failed");
    }
    if (in) fclose(in);
    return NULL;
}

#define CHECK(x) do { int e_ = (x); if (e_ != AIRSPY_SUCCESS) { \
    fprintf(stderr, "%s: %s\n", #x, airspy_error_name((enum airspy_error)e_)); return 1; } } while (0)

int main(int argc, char** argv)
{
    int port = 5600, bias = 0, c;
    uint32_t freq = 530000000, rate = 10000000;
    const char* gain = "l15";
    while ((c = getopt(argc, argv, "p:f:r:g:b")) != -1) {
        switch (c) {
        case 'p': port = atoi(optarg); break;
        case 'f': freq = (uint32_t)atof(optarg); break;
        case 'r': rate = (uint32_t)atof(optarg); break;
        case 'g': gain = optarg; break;
        case 'b': bias = 1; break;
        default:
            fprintf(stderr, "Usage: %s [-p port] [-f Hz] [-r rate] [-g sN|lN|mL,M,V|agc] [-b]\n", argv[0]);
            return 1;
        }
    }
    signal(SIGPIPE, SIG_IGN);
    ring = malloc(RING);
    memset(ring, 0, RING);

    CHECK(airspy_init());
    CHECK(airspy_open(&dev));
    CHECK(airspy_set_sample_type(dev, AIRSPY_SAMPLE_INT16_IQ));
    CHECK(airspy_set_samplerate(dev, rate));
    CHECK(airspy_set_rf_bias(dev, bias));
    CHECK(airspy_set_freq(dev, freq));
    if (set_gain(gain) != AIRSPY_SUCCESS) { fprintf(stderr, "bad gain %s\n", gain); return 1; }

    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons(port), .sin_addr.s_addr = INADDR_ANY };
    if (bind(ls, (struct sockaddr*)&a, sizeof a) || listen(ls, 1)) { perror("bind"); return 1; }
    fprintf(stderr, "listening on port %d: %u Hz, %.2f MS/s, gain %s\n", port, freq, rate / 1e6, gain);

    for (;;) {
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) continue;
        int sz = 8 << 20;
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof sz);
        char hdr[128];
        int hl = snprintf(hdr, sizeof hdr, "AIRSPY cs16 rate=%u freq=%u\n", rate, freq);
        if (write(fd, hdr, hl) != hl) { close(fd); continue; }
        head = tail = 0;
        dropped = overflow = 0;
        pthread_t ct;
        pthread_create(&ct, NULL, control, &fd);
        fprintf(stderr, "client connected\n");
        if (airspy_start_rx(dev, rx, NULL) != AIRSPY_SUCCESS) { close(fd); continue; }
        uint64_t reported = 0, sent = 0;
        for (;;) {
            pthread_mutex_lock(&mu);
            while (head == tail) pthread_cond_wait(&cv, &mu);
            uint64_t h = head;
            pthread_mutex_unlock(&mu);
            size_t at = tail % RING, n = h - tail;
            if (n > RING - at) n = RING - at;
            ssize_t w = write(fd, ring + at, n);
            if (w <= 0) break;
            tail += w;
            sent += w;
            if (dropped + overflow != reported) {
                reported = dropped + overflow;
                fprintf(stderr, "lost samples: usb %llu, ring overflow %llu\n", (unsigned long long)dropped,
                        (unsigned long long)overflow);
            }
        }
        airspy_stop_rx(dev);
        shutdown(fd, SHUT_RDWR);
        close(fd);
        pthread_join(ct, NULL);
        fprintf(stderr, "client gone after %.1f s of samples\n", sent / 4.0 / rate);
    }
}
