// Ray tracing in a weekend, ported from raytracing-nim (branch optimized) to C.
// Renders the random sphere scene to ray.tga (and ray.ppm with "ppm").
//
//   gcc -O3 -march=native -ffp-contract=off -fopenmp main.c -o ray -lm
//   ./ray [samples] [ppm] [--threads n]
//
// The math, the random numbers and the scene are those of raytracing-nim,
// raytracing-goose and raytracing-bend2, operation by operation and all in
// float, so all four write the same image. -ffp-contract=off keeps gcc from
// fusing multiply-adds, which would change a few low bits. The hit test reads
// the spheres as four flat float arrays in a branch-free pass the compiler
// vectorizes, and OpenMP hands out one row at a time to the threads
// (without -fopenmp it builds and renders on one thread).

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#else
// one thread, so CPU time is wall time
static int omp_get_num_procs(void) { return 1; }
static double omp_get_wtime(void) { return (double)clock() / CLOCKS_PER_SEC; }
#endif

enum { W = 1200, H = 600, MAX_SPHERES = 512 };
static const float FAR = 1000000000.0f;
static const float T_MIN = 0.01f;

typedef struct { float x, y, z; } V3;
typedef struct { V3 a, b; } Ray;
typedef enum { LAMBERTIAN, METALIC, DIELECTRIC } MatKind;
typedef struct {
    MatKind kind;
    V3 albedo;
    float param; // fuzz or refraction
} Mat;
typedef struct { V3 origin, corner, hor, vert, u, v; float lens; } Cam;

// Vec
// ---

static inline V3 vec(float x, float y, float z) { return (V3){x, y, z}; }
static inline V3 add(V3 a, V3 b) { return vec(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V3 sub(V3 a, V3 b) { return vec(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline V3 mul(V3 a, V3 b) { return vec(a.x * b.x, a.y * b.y, a.z * b.z); }
static inline V3 scale(V3 v, float k) { return vec(v.x * k, v.y * k, v.z * k); }
static inline V3 divk(V3 v, float k) { return vec(v.x / k, v.y / k, v.z / k); }
static inline V3 neg(V3 v) { return vec(0.0f - v.x, 0.0f - v.y, 0.0f - v.z); }
static inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(V3 a, V3 b) {
    return vec(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline float len(V3 v) { return sqrtf(dot(v, v)); }
// not a plain normalize: the + 0.0001 is the Nim original's
static inline V3 unit_of(V3 v) { return scale(v, 1.0f / (len(v) + 0.0001f)); }
static inline V3 reflect(V3 v, V3 n) { return sub(v, scale(n, dot(v, n) * 2.0f)); }

static const V3 ZERO = {0.0f, 0.0f, 0.0f};
static const V3 ONE = {1.0f, 1.0f, 1.0f};

// Random
// ------
// As in the Bend port: a xorshift32 state, and each pixel seeds its own
// from its index. A state is fresh until read: u reads it, next steps past it.

static uint32_t rng_hash(uint32_t x) {
    uint32_t a = (x ^ (x >> 16)) * 2146121005u;
    uint32_t b = (a ^ (a >> 15)) * 2221713035u;
    return b ^ (b >> 16);
}

static inline uint32_t next(uint32_t s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline uint32_t next2(uint32_t s) { return next(next(s)); }
static inline uint32_t next3(uint32_t s) { return next(next(next(s))); }

// rand(1f): the float in [0, 1) of a state
static inline float u(uint32_t s) { return (float)(s >> 8) / 16777216.0f; }
static float at(uint32_t h, uint32_t j) { return u(rng_hash(h + j)); }

// the point in [-1, 1]^3 drawn from s, next(s) and next2(s)
static inline V3 vec3_of(uint32_t s) {
    uint32_t s1 = next(s);
    return vec(2.0f * u(s) - 1.0f, 2.0f * u(s1) - 1.0f, 2.0f * u(next(s1)) - 1.0f);
}

static inline V3 vec2_of(uint32_t s) { return vec(2.0f * u(s) - 1.0f, 2.0f * u(next(s)) - 1.0f, 0.0f); }

// randInSphere and randInDisk: the state whose point is accepted. As in the
// old v3.nim, a point is accepted when it lies outside the unit ball, and
// the search gives up after 64 redraws.
static uint32_t in_sphere(uint32_t s) {
    for (int k = 0; k < 64; k++) {
        V3 p = vec3_of(s);
        if (dot(p, p) >= 1.0f) return s;
        s = next3(s);
    }
    return s;
}

static uint32_t in_disk(uint32_t s) {
    for (int k = 0; k < 64; k++) {
        V3 p = vec2_of(s);
        if (dot(p, p) >= 1.0f) return s;
        s = next2(s);
    }
    return s;
}

// Camera
// ------

static Cam new_cam(V3 from, V3 to) {
    V3 vup = vec(0.0f, 1.0f, 0.0f);
    V3 dist = sub(from, to);
    V3 w = unit_of(dist);
    V3 uu = unit_of(cross(vup, w));
    V3 v = cross(w, uu);
    float fd = len(dist);
    float pi = 3.14159265f;
    float hh = tanf(20.0f * pi / 180.0f / 2.0f);
    float hw = 2.0f * hh;
    // v points up; rows go top to bottom, so the corner is the top left
    // and the vertical span points down
    V3 corner = sub(add(sub(from, scale(uu, hw * fd)), scale(v, hh * fd)), scale(w, fd));
    float lens = 0.005f;
    return (Cam){from, corner, scale(uu, hw * fd * 2.0f), scale(v, 0.0f - hh * fd * 2.0f),
                 uu, v, lens / 2.0f};
}

// d: the randInDisk() point for the lens
static inline Ray cam_ray(const Cam *c, float pu, float pv, V3 d) {
    V3 offset = add(scale(c->u, d.x * c->lens), scale(c->v, d.y * c->lens));
    V3 uh = scale(c->hor, pu);
    V3 vv = sub(sub(scale(c->vert, pv), c->origin), offset);
    return (Ray){sub(c->origin, offset), add(c->corner, add(uh, vv))};
}

// Scene
// -----
// Plain global arrays, written once before the threads start.

static int n;
static float ox[MAX_SPHERES], oy[MAX_SPHERES], oz[MAX_SPHERES], rr[MAX_SPHERES]; // hot loop
static float rad[MAX_SPHERES];
static Mat mats[MAX_SPHERES];

static void add_sphere(V3 o, float r, Mat m) {
    ox[n] = o.x;
    oy[n] = o.y;
    oz[n] = o.z;
    rr[n] = r * r;
    rad[n] = r;
    mats[n] = m;
    n++;
}

// a cell's material from its random numbers h + 3, h + 4, ..
static Mat pick_mat(float mp, uint32_t h) {
    if (mp < 0.8f)
        return (Mat){LAMBERTIAN, vec(at(h, 3) * at(h, 4), at(h, 5) * at(h, 6), at(h, 7) * at(h, 8)), 0.0f};
    if (mp < 0.95f)
        return (Mat){METALIC,
                     vec(0.5f * (at(h, 3) + 1.0f), 0.5f * (at(h, 4) + 1.0f), 0.5f * (at(h, 5) + 1.0f)),
                     0.01f};
    return (Mat){DIELECTRIC, ZERO, 1.5f};
}

// The Bend scene is a list built by prepending: the ground, the kept cells
// from the last to the first, then the three big spheres. Same order here,
// so a tie between two spheres goes the same way.
static void build_scene(void) {
    add_sphere(vec(0.0f, -1000.0f, 0.0f), 1000.0f, (Mat){LAMBERTIAN, vec(0.5f, 0.5f, 0.5f), 0.0f});
    float tilt = 0.2f;
    for (uint32_t k = 484; k-- > 0;) {
        // the 22 x 22 grid, cell k at (k / 22 - 11, k % 22 - 11)
        uint32_t h = k * 16 + 1000;
        float mp = at(h, 0);
        float cx = (float)(k / 22) - 11.0f + 0.9f + at(h, 1);
        float cz = (float)(k % 22) - 11.0f + 0.9f + at(h, 2);
        V3 c = vec(cx, 0.2f, cz);
        if (len(sub(c, vec(4.0f, 0.2f, 0.0f))) > 0.9f) {
            float cy = 0.2f - tilt / 45.0f * len(c);
            add_sphere(vec(cx, cy, cz), 0.2f, pick_mat(mp, h));
        }
    }
    add_sphere(vec(0.0f, 1.0f, 0.0f), 1.0f, (Mat){DIELECTRIC, ZERO, 1.5f});
    add_sphere(vec(-4.0f, 1.0f, 0.0f), 1.0f, (Mat){LAMBERTIAN, vec(0.4f, 0.2f, 0.1f), 0.0f});
    add_sphere(vec(4.0f, 1.0f, 0.0f), 1.0f, (Mat){METALIC, vec(0.7f, 0.6f, 0.5f), 0.01f});
}

// Hits
// ----

// The nearest sphere in (0.01, FAR): its index (-1 on a miss), t in *t.
// Same arithmetic as Sphere.hit in Bend, in two passes. The first has no
// branches, so the compiler vectorizes it: qb and disc for every sphere.
// The second only takes the sqrt of the few with disc > 0.
static int hit(Ray r, float *t) {
    float qbs[MAX_SPHERES], discs[MAX_SPHERES];
    V3 a = r.a, b = r.b;
    float qa = dot(b, b);
    for (int i = 0; i < n; i++) {
        float cx = a.x - ox[i];
        float cy = a.y - oy[i];
        float cz = a.z - oz[i];
        float qb = cx * b.x + cy * b.y + cz * b.z;
        float qc = cx * cx + cy * cy + cz * cz - rr[i];
        qbs[i] = qb;
        discs[i] = qb * qb - qa * qc;
    }
    float closest = FAR;
    int best = -1;
    for (int i = 0; i < n; i++) {
        float disc = discs[i];
        if (disc > 0.0f) {
            float qb = qbs[i];
            float sq = sqrtf(disc);
            float tm = (0.0f - qb - sq) / qa;
            if (tm > T_MIN && tm < closest) {
                closest = tm;
                best = i;
            } else {
                float tp = (0.0f - qb + sq) / qa;
                if (tp > T_MIN && tp < closest) {
                    closest = tp;
                    best = i;
                }
            }
        }
    }
    *t = closest;
    return best;
}

// Color
// -----

static V3 sky(V3 d) {
    float t = 0.5f * (unit_of(d).y + 1.0f);
    return add(scale(ONE, 1.0f - t), scale(vec(0.5f, 0.7f, 1.0f), t));
}

static float schlick(float cosine, float ri) {
    float r0 = (1.0f - ri) / (1.0f + ri);
    float r = r0 * r0;
    return r + (1.0f - r) * powf(1.0f - cosine, 5.0f);
}

// Up to 49 bounces, then a last hit test, whose hit is black.
// Returns the color; *s is the generator state, read and advanced.
static V3 color(Ray ray, uint32_t *sp) {
    V3 acc = ONE;
    uint32_t s = *sp;
    float t;
    for (int bounce = 0; bounce < 49; bounce++) {
        int i = hit(ray, &t);
        if (i < 0) {
            *sp = s;
            return mul(acc, sky(ray.b));
        }
        V3 b = ray.b;
        V3 p = add(ray.a, scale(b, t));
        V3 nrm = divk(sub(p, vec(ox[i], oy[i], oz[i])), rad[i]);
        Mat m = mats[i];
        switch (m.kind) {
        case LAMBERTIAN: {
            uint32_t c = in_sphere(s);
            V3 target = add(add(p, nrm), vec3_of(c));
            ray = (Ray){p, sub(target, p)};
            acc = mul(acc, m.albedo);
            s = next3(c);
            break;
        }
        case METALIC: {
            uint32_t c = in_sphere(s);
            V3 d = add(reflect(unit_of(b), nrm), scale(vec3_of(c), m.param));
            s = next3(c);
            if (dot(d, nrm) <= 0.0f) {
                *sp = s;
                return ZERO;
            }
            ray = (Ray){p, d};
            acc = mul(acc, m.albedo);
            break;
        }
        case DIELECTRIC: {
            float refraction = m.param;
            float bn = dot(b, nrm);
            int inside = bn > 0.0f;
            V3 out = inside ? neg(nrm) : nrm;
            float ni = inside ? refraction : 1.0f / refraction;
            float cos0 = 0.0f - bn / len(b);
            float cosine = inside ? 0.0f - cos0 * refraction : cos0;
            V3 nv = unit_of(b);
            float dt = dot(nv, out);
            float disc = 1.0f - ni * ni * (1.0f - dt * dt);
            int through = disc > 0.0f && u(s) > schlick(cosine, refraction);
            V3 d = through ? sub(scale(sub(nv, scale(out, dt)), ni), scale(out, sqrtf(disc)))
                           : reflect(b, nrm);
            ray = (Ray){p, d};
            s = next(s);
            break;
        }
        }
    }
    *sp = s;
    return hit(ray, &t) < 0 ? mul(acc, sky(ray.b)) : ZERO;
}

static uint8_t to_byte(float x) { return (uint8_t)((uint32_t)(255.99f * sqrtf(x)) & 255); }

// Render
// ------

// One image line into px, as r, g, b bytes.
static void render_row(const Cam *c, int y, int ns, uint8_t *px) {
    for (int x = 0; x < W; x++) {
        uint32_t s = rng_hash((uint32_t)(y * W + x + 1));
        V3 sum = ZERO;
        for (int k = 0; k < ns; k++) {
            uint32_t d = in_disk(next2(s));
            Ray r = cam_ray(c, ((float)x + u(s)) / (float)W, ((float)y + u(next(s))) / (float)H,
                            vec2_of(d));
            uint32_t s2 = next2(d);
            sum = add(sum, color(r, &s2));
            s = s2;
        }
        V3 m = divk(sum, (float)ns);
        px[x * 3] = to_byte(m.x);
        px[x * 3 + 1] = to_byte(m.y);
        px[x * 3 + 2] = to_byte(m.z);
    }
}

// Image files
// -----------

static void save(const char *path, const uint8_t *bytes, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(bytes, 1, len, f) != len || fclose(f) != 0) {
        fprintf(stderr, "cannot write %s\n", path);
        exit(1);
    }
    printf("wrote %s\n", path);
}

// targa stores rows bottom up, as b, g, r
static void write_tga(const uint8_t *img) {
    static uint8_t out[18 + W * H * 3];
    const uint8_t head[18] = {0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, W & 255, W >> 8, H & 255, H >> 8, 24, 0};
    memcpy(out, head, 18);
    uint8_t *o = out + 18;
    for (int y = H - 1; y >= 0; y--)
        for (int x = 0; x < W; x++) {
            const uint8_t *p = img + (y * W + x) * 3;
            *o++ = p[2];
            *o++ = p[1];
            *o++ = p[0];
        }
    save("ray.tga", out, sizeof out);
}

static void write_ppm(const uint8_t *img) {
    FILE *f = fopen("ray.ppm", "wb");
    if (!f) {
        fprintf(stderr, "cannot write ray.ppm\n");
        exit(1);
    }
    fprintf(f, "P3\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H; i++) fprintf(f, "%d %d %d\n", img[i * 3], img[i * 3 + 1], img[i * 3 + 2]);
    fclose(f);
    printf("wrote ray.ppm\n");
}

// Main
// ----

int main(int argc, char **argv) {
    int ns = 64, want_ppm = 0, threads = omp_get_num_procs();
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "ppm") == 0) {
            want_ppm = 1;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            int k = atoi(argv[++i]);
            if (k > 0) threads = k;
        } else {
            int k = atoi(argv[i]);
            if (k > 0) ns = k;
        }
    }
    printf("rendering %dx%d at %d samples per pixel\n", W, H, ns);
    build_scene();
    Cam cam = new_cam(vec(-1.0f, 1.0f, 18.0f), vec(0.0f, 1.0f, -1.0f));
    static uint8_t img[W * H * 3];
    double t0 = omp_get_wtime();
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int y = 0; y < H; y++) render_row(&cam, y, ns, img + y * W * 3);
    printf("rendered in %d ms\n", (int)((omp_get_wtime() - t0) * 1000));
    fflush(stdout);
    write_tga(img);
    if (want_ppm) write_ppm(img);
    return 0;
}
