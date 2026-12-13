// A bounded suffix predictor for a single CPU stream. See scaling.md for the rule.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using Byte = unsigned char;
using Pos = std::uint32_t;
constexpr int MaxContext = 64, MaxCandidates = 24, Bins = 8 * 3 * 2;
constexpr double Mass[] = {.02, .05, .10, .20, .35, .50, .70, .90, .99};

// Stable for arbitrarily small neural probabilities.
double softplus(double x) {
    return x > 32 ? x : std::log1p(std::exp(x));
}

// The unmodified distribution has prior 1/2. All other experts share
// the rest. Track relative log weights so a rare hit can revive an expert.
struct Bank {
    std::array<double, 9> score;
    double mean = 0;

    Bank() {
        score.fill(-std::log(double(score.size())));
        for (double m : Mass) mean += .5 * m / score.size();
    }

    double observe(double q, double logp) {
        const double ratio = q > 0 ? std::log(q) - logp : 0;
        const double gain = std::log1p(-mean) + (q > 0 ? softplus(std::log(mean/(1-mean))+ratio) : 0);
        double peak = 0;
        for (int j = 0; j < int(score.size()); ++j) {
            const double m = Mass[j];
            score[j] += std::log1p(-m);
            if (q > 0) score[j] += softplus(std::log(m/(1-m)) + ratio);
            peak = std::max(peak, score[j]);
        }
        refresh(peak);
        return gain;
    }

    void refresh(double peak) {
        double normalizer = std::exp(-peak), numerator = 0;
        for (int j = 0; j < int(score.size()); ++j) {
            const double w = std::exp(score[j] - peak);
            numerator += w * Mass[j];
            normalizer += w;
        }
        mean = numerator / normalizer;
    }
};

int band(int length) {
    if (length < 7) return length - 4;
    if (length <= 8) return 3;
    if (length <= 12) return 4;
    if (length <= 16) return 5;
    return length <= 24 ? 6 : 7;
}

// Integrate a single global choice and all 2^8 assignments by match length.
// D[b] is log P_information / P_length on the observations in band b.
// A separate half of the prior stays on the original neural predictor.
struct Selector {
    std::array<double,8> D{};
    double gain = 0;  // log P_length / P_neural

    static double sigmoid(double x) {
        const double z = std::exp(-std::abs(x));
        return x < 0 ? z/(1+z) : 1/(1+z);
    }

    void observe(int b, double length, double information) {
        D[b] += information - length;
        gain += length;
    }

    std::array<double,2> weights(int b) const {
        double joint = 0, independent = 0;
        for (double d : D) {
            joint += d;
            independent += softplus(d) - std::log(2.);
        }
        const double tied = softplus(joint) - std::log(2.);
        const double share = sigmoid(tied - independent);
        const double information = share*sigmoid(joint) + (1-share)*sigmoid(D[b]);
        const double use = sigmoid(gain + independent + softplus(tied-independent) - std::log(2.));
        return {use*(1-information), use*information};
    }
};

struct Prediction {
    std::array<Bank, Bins> banks;
    std::array<double, 256> q{};
    int pending = 0;

    double commit(Byte x, double lp) {
        return banks[pending].observe(q[x], lp);
    }

    double prepare(const Byte *atoms, int used, int depth, const float *lp) {
        Byte best = atoms[0];
        double total = 0;
        for (int j = 0; j < used; ++j) {
            const Byte c = atoms[j];
            total += q[c];
            if (q[c] > q[best]) best = c;
        }
        for (int j = 0; j < used; ++j) q[atoms[j]] /= total;
        const int conf = (lp[best] >= -std::log(64.)) + (lp[best] >= -std::log(4.));
        pending = (depth*3 + conf)*2 + (q[best] >= .75);
        return banks[pending].mean;
    }
};

struct Forecast {
    Pos end = 0, key = 0;
    std::array<double, MaxContext> factors{};
    std::array<float, 256> last{};
    int depth = 0, used = 0;
    std::array<Byte, MaxCandidates> atoms{};
    Prediction length, information;
    Selector selector;
    // One advancing source survives eviction from the short-key probe set.
    Pos leader = 0, origin = 0;
    int span = 0, pending = 0, span_limit = MaxContext;
    std::array<Bank, 8*3> tracking;
    Bank local;
    bool prompt_bank = false;

    bool covers_prompt() const {
        return prompt_bank && leader && leader < origin && Pos(span) == end-origin;
    }
};

struct Continuation : Forecast {
    const Pos horizon;
    std::vector<Byte> text;
    std::vector<Pos> head, previous;
    struct Undo { Pos bucket, head, link; Byte old; };
    std::vector<Forecast> saved;
    std::vector<Undo> journal;
    std::size_t limit = 0;

    explicit Continuation(Pos n) : horizon(n), text(n), head(n/4), previous(n) {}

    Pos bucket() const {
        return ((key * 0x9e3779b97f4a7c15ULL) >> 32) % head.size();
    }

    void insert(Byte x) {
        if (end >= 4) {
            Pos &start = head[bucket()];
            previous[end % horizon] = start;
            start = end;
        }
        text[end % horizon] = x;
        key = (key << 8) | x;
        ++end;
    }

    void step(Byte x, const float *past, const float *lp, float *by_length, float *by_info,
              float *mixture, float *cursor) {
        if (leader) {
            // The previously predicted byte still resides in the ring.
            const bool hit = text[leader % horizon] == x;
            const double gain = tracking[pending].observe(hit ? 1. : 0., past[x]);
            // The reference for the prompt bank is the full streaming predictor.
            if (covers_prompt()) local.observe(hit ? 1. : 0., past[x]+gain);
            if (hit) {
                // The distance to the source is invariant as both ends advance.
                span = std::min({span+1, span_limit, int(horizon-(end-leader))});
                ++leader;
            } else {
                leader = 0;
                span = 0;
            }
        }
        if (used) {
            selector.observe(depth, length.commit(x, past[x]), information.commit(x, past[x]));
            for (int j = 0; j < used; ++j) length.q[atoms[j]] = information.q[atoms[j]] = 0;
            used = 0;
        }
        // Only the current suffix needs likelihoods. Forget them after 64 bytes.
        const double inverse = end ? std::exp(std::min(std::log(256.), -double(past[x]))) : 256.;
        factors[end % MaxContext] = .875 * inverse;
        if (limit) {
            const Pos at = end % horizon, k = bucket();
            journal.push_back({k, head[k], previous[at], text[at]});
        }
        insert(x);
        if (end <= 4) return;

        // Hashes only select locations to check. Verify every matched byte.
        std::array<double, MaxContext+1> evidence;
        double product = 1;
        int computed = 0, longest = 0, probes = 0;
        for (Pos p = head[bucket()]; p && end - p <= horizon - 4 && probes < MaxCandidates;
             p = previous[p % horizon], ++probes) {
            const Pos limit = std::min({Pos(MaxContext), p, horizon - (end-p)});
            int match = 0;
            while (Pos(match) < limit &&
                   text[(end-match-1) % horizon] == text[(p-match-1) % horizon]) ++match;
            if (match < 4) continue;
            // Caller-supplied boundaries exclude accidental evidence before a new
            // question. The ordinary streaming case leaves origin at zero.
            const int eligible = int(std::min(Pos(match),end-origin));
            if (eligible >= 4 && (eligible > span || (eligible == span && p > leader))) {
                span = eligible;
                leader = p;
            }
            longest = std::max(longest, match);
            // Sum evidence for all possible starts of the matching run.
            while (computed < match) {
                ++computed;
                product *= factors[(end-computed) % MaxContext];
                evidence[computed] = product + (computed > 4 ? evidence[computed-1] : 0);
            }
            const Byte c = text[p % horizon];
            if (!length.q[c]) atoms[used++] = c;
            length.q[c] += std::sqrt((std::ldexp(2., match)-16) / (end-p));
            information.q[c] += std::sqrt(evidence[match] / (end-p));
        }
        if (leader) {
            const Byte c = text[leader % horizon];
            const int conf = (lp[c] >= -std::log(64.)) + (lp[c] >= -std::log(4.));
            pending = band(span)*3 + conf;
            double mass = tracking[pending].mean;
            if (covers_prompt()) mass += (1-mass)*local.mean;
            if (cursor && mass > 0)
                cursor[c] += float(softplus(std::log(mass/(1-mass)) - lp[c]));
        }
        if (!used) return;
        depth = band(longest);
        const double m = length.prepare(atoms.data(), used, depth, lp);
        const double n = information.prepare(atoms.data(), used, depth, lp);
        const auto w = selector.weights(depth);
        const double residual = 1 - w[0]*m - w[1]*n;
        // Only the sparse support needs a logit adjustment. All three
        // predictions share a single lookup, history and collection of atoms.
        for (int j = 0; j < used; ++j) {
            const Byte c = atoms[j];
            const double a = m*length.q[c], b = n*information.q[c];
            if (by_length) by_length[c] += float(softplus(std::log(a/(1-m)) - lp[c]));
            if (by_info) by_info[c] += float(softplus(std::log(b/(1-n)) - lp[c]));
            if (mixture && w[0]+w[1] > 0)
                mixture[c] += float(softplus(std::log((w[0]*a+w[1]*b)/residual) - lp[c]));
        }
    }
};
}  // namespace

extern "C" {
Continuation *continuation_create(Pos horizon) {
    if (horizon < 5 || horizon > (1U << 26)) return nullptr;
    try {
        return new Continuation(horizon);
    } catch (...) {
        return nullptr;
    }
}
Continuation *continuation_clone(const Continuation *state) {
    try {
        return new Continuation(*state);
    } catch (...) {
        return nullptr;
    }
}
void continuation_delete(Continuation *state) { delete state; }

void continuation_prompt_v2(Continuation *state, int extend, int adapt) {
    state->prompt_bank = adapt;
    state->local = Bank();
    state->span_limit = extend ? int(state->horizon) : MaxContext;
    state->origin = state->end;
    state->leader = 0;
    state->span = 0;
}

// A complete source has copy mass at least local.mean. Conditional on a
// hit every positive copy strength gets relatively more posterior weight.
// No future neural probabilities are needed if that lower bound exceeds 1/2
// and the same source is guaranteed to stay active through the final byte.
std::size_t continuation_certified(const Continuation *s, Byte *out, std::size_t count) {
    if (!s || !s->covers_prompt() || !count) return 0;
    const Pos gap = s->end - s->leader;
    const Pos cap = std::min(s->horizon-gap, Pos(s->span_limit));
    if (Pos(s->span)>cap) return 0;
    const Pos room = std::min(cap-Pos(s->span)+1,s->origin-s->leader);
    if (count>room || count>std::numeric_limits<Pos>::max()-s->end+std::size_t(1)) return 0;
    // Each global bank used during a run of hits also has nondecreasing
    // mean. Check all possible neural confidence bins before skipping.
    if (!(s->local.mean >= .51)) {
        for (int depth=band(s->span); depth<=band(s->span+int(count)-1); ++depth)
            for (int b=3*depth; b<3*depth+3; ++b) {
                const double m = s->tracking[b].mean;
                if (!(m+(1-m)*s->local.mean >= .51)) return 0;
            }
    }
    if (s->span < MaxContext && count>1) {
        // Prove all newer locations were checked. A longer matching run
        // from a newer source would imply a newer full match already.
        Pos p = s->head[s->bucket()];
        int examined = 0;
        while (p>s->leader && ++examined<MaxCandidates) p = s->previous[p%s->horizon];
        if (p!=s->leader) return 0;
    }
    if (out) {
        for (std::size_t j=0; j<count; ++j) out[j] = s->text[(s->leader+j)%s->horizon];
    }
    return count;
}

// A marked cursor question never needs the last forecast, any multi-source
// bank or the old leader. The global cursor banks do survive that boundary.
// Export their log weights plus the cached means, never raw structs or pointers.
int continuation_tracking(const Continuation *s, double *out, std::size_t count) {
    if (!s || !out || s->limit || s->origin || s->prompt_bank ||
        s->end > s->horizon || count != s->tracking.size()*10) return 0;
    for (const Bank &bank : s->tracking) {
        for (double v : bank.score) *out++ = v;
        *out++ = bank.mean;
    }
    return 1;
}

// Only for cursor histories. A marked question or a deliberately cold
// restart has no preceding forecast. Multi-source banks are not restored.
int continuation_index(Continuation *s, const Byte *data, std::size_t n,
                       const double *stats, std::size_t count) {
    if (!s || !data || !n || n > s->horizon || !stats || s->end || s->limit ||
        count != s->tracking.size()*10) return 0;
    auto banks = s->tracking;
    for (Bank &bank : banks) {
        double peak = 0.;
        for (double &v : bank.score) {
            v = *stats++;
            if (!std::isfinite(v)) return 0;
            peak = std::max(peak,v);
        }
        bank.refresh(peak);
        const double m = *stats++;
        if (!(m >= 0 && m <= 1 && std::abs(m-bank.mean) < 1e-12)) return 0;
        bank.mean = m;
    }
    s->tracking = banks;
    for (std::size_t i = 0; i < n; ++i) s->insert(data[i]);
    return 1;
}

std::size_t continuation_storage(const Continuation *state) {
    return sizeof(Continuation) + state->text.capacity() +
           sizeof(Pos) * (state->previous.capacity() + state->head.capacity());
}

std::size_t continuation_begin(Continuation *state, std::size_t limit) {
    if (!state || !limit || state->limit || limit > std::numeric_limits<Pos>::max()-state->end) return 0;
    try {
        state->journal.reserve(limit);
        state->saved.push_back(*state);
        state->limit = limit;
        return state->journal.capacity()*sizeof(Continuation::Undo) + state->saved.capacity()*sizeof(Forecast);
    } catch (...) {
        return 0;
    }
}

void continuation_restore(Continuation *state) {
    if (!state->limit) return;
    while (!state->journal.empty()) {
        const auto &entry = state->journal.back();
        const Pos at = --state->end % state->horizon;
        state->text[at] = entry.old;
        state->head[entry.bucket] = entry.head;
        state->previous[at] = entry.link;
        state->journal.pop_back();
    }
    static_cast<Forecast&>(*state) = state->saved.back();
    state->saved.pop_back();
    state->limit = 0;
}

int continuation_predict4(Continuation *state, const Byte *data, std::size_t n, const float *logp,
                         float *length, float *information, float *mixture, float *cursor) {
    if (!state || !data || !logp || !n || n > std::numeric_limits<Pos>::max()-state->end ||
            (state->limit && n > state->limit-state->journal.size()))
        return 0;
    const float *previous = state->last.data();
    for (std::size_t i = 0; i < n; ++i) {
        const float *current = logp + 256*i;
        state->step(data[i], previous, current, length, information, mixture, cursor);
        previous = current;
        if (length) length += 256;
        if (information) information += 256;
        if (mixture) mixture += 256;
        if (cursor) cursor += 256;
    }
    std::memcpy(state->last.data(), previous, sizeof(float)*256);
    return 1;
}
}
