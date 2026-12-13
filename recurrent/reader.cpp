// Exact streaming successor lookup. Compile with a C++17 compiler, see README.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using Byte = unsigned char;
using Pos = std::uint32_t;

// A bucket holds the newest successor position. Each position links to the
// preceding one in its bucket. Links expire before their ring slots are reused.
struct Table {
    Pos width, pending = 0;
    std::vector<Pos> head, previous;

    Table(Pos width, Pos span)
        : width(width), head(std::max(Pos(1), span / 4)), previous(span) {}

    Pos bucket(const Byte *key) const {
        std::uint64_t low = 0, high = 0;
        std::memcpy(&low, key, std::min(width, Pos(8)));
        if (width == 16) std::memcpy(&high, key + 8, 8);
        low ^= high * 0xd6e8feb86659fd93ULL;
        low *= 0x9e3779b97f4a7c15ULL;
        return (low ^ (low >> 32)) % head.size();
    }

    // Position t indexes the preceding width bytes. Any position earlier
    // than n-span is already unreachable on the first subsequent query.
    void index(const Byte *data, Pos n) {
        const Pos span = Pos(previous.size());
        if (n < width || span <= width) return;
        const Pos first = std::max(width, n > span ? n - span : 0);
        Pos slot = first % span;
        for (Pos t = first; t < n; ++t) {
            Pos &last = head[bucket(data + t - width)];
            previous[slot] = last;
            last = t;
            if (++slot == span) slot = 0;
        }
        pending = bucket(data + n - width);
    }

    Pos step(const Byte *text, Pos horizon, Pos t) {
        if (t + 1 < width || previous.size() <= width) return 0;
        if (t >= width) {
            previous[t % previous.size()] = head[pending];
            head[pending] = t;
        }
        const Byte *key = text + (t + 1 - width) % horizon;
        pending = bucket(key);
        for (Pos p = head[pending]; p && t - p + width < previous.size();
             p = previous[p % previous.size()]) {
            // Equal hashes alone never authorize a read. The previous address
            // and successor must both be inside the visible history.
            if (std::memcmp(key, text + (p - width) % horizon, width) == 0) return p;
        }
        return 0;
    }
};

struct Reader {
    Pos end = 0, horizon;
    std::vector<Byte> text;
    std::array<Table, 5> tables;
    struct Undo {
        Byte old;
        struct Change { Pos pending, head, link; };
        std::array<Change,5> tables;
    };
    std::vector<Undo> journal;
    std::size_t limit = 0;

    Reader(Pos window, Pos horizon) : horizon(horizon), text(horizon + 16),
        tables{{{2, window}, {4, window}, {6, window}, {8, horizon}, {16, horizon}}} {}

    void push(Byte b, Byte *out, std::size_t stride) {
        const Pos pos = end % horizon;
        if (limit) {
            Undo event;
            event.old = text[pos];
            for (unsigned i = 0; i < tables.size(); ++i) {
                const Table &t = tables[i];
                event.tables[i] = {t.pending,t.head[t.pending],t.previous[end % t.previous.size()]};
            }
            journal.push_back(event);
        }
        text[pos] = b;
        if (pos < 16) text[pos + horizon] = b;  // contiguous view across the wrap
        Byte local = 0, depth = 0, remote = 0, quarters = 0;
        for (Table &table : tables) {
            const Pos p = table.step(text.data(), horizon, end);
            if (!p) continue;
            if (table.width <= 6) {
                local = text[p % horizon];
                depth = table.width / 2;
            } else if (depth < 3) {
                remote = text[p % horizon];
                quarters = table.width / 8;
            }
        }
        ++end;
        out[0] = local;
        out[stride] = depth;
        out[stride * 2] = remote;
        out[stride * 3] = quarters;
    }
};
}  // namespace

extern "C" {
Reader *reader_create(Pos window, Pos horizon) {
    if (!window || window > horizon || horizon < 16 || horizon > (1U << 26)) return nullptr;
    try {
        return new Reader(window, horizon);
    } catch (...) {
        return nullptr;
    }
}

Reader *reader_clone(const Reader *r) {
    try {
        return new Reader(*r);
    } catch (...) {
        return nullptr;
    }
}

void reader_delete(Reader *r) { delete r; }

std::size_t reader_storage(const Reader *r) {
    std::size_t bytes = r->text.capacity();
    for (const Table &table : r->tables)
        bytes += sizeof(Pos) * (table.head.capacity() + table.previous.capacity());
    return bytes;
}

// Scoped sequential trials can restore the prefix without copying a full index.
std::size_t reader_begin(Reader *r, std::size_t limit) {
    if (!r || !limit || r->limit || limit > std::numeric_limits<Pos>::max()-r->end) return 0;
    try {
        r->journal.reserve(limit);
        r->limit = limit;
        return r->journal.capacity() * sizeof(Reader::Undo);
    } catch (...) {
        return 0;
    }
}

void reader_restore(Reader *r) {
    while (!r->journal.empty()) {
        const auto &entry = r->journal.back();
        const Pos pos = --r->end % r->horizon;
        r->text[pos] = entry.old;
        if (pos < 16) r->text[pos+r->horizon] = entry.old;
        for (unsigned i = 0; i < r->tables.size(); ++i) {
            const auto &old = entry.tables[i];
            Table &t = r->tables[i];
            t.pending = old.pending;
            t.head[t.pending] = old.head;
            t.previous[r->end % t.previous.size()] = old.link;
        }
        r->journal.pop_back();
    }
    r->limit = 0;
}

// Recreate a fresh index using only the supplied bytes. Successor lookups
// have no persistent side effects once the pending bucket has been noted.
int reader_index(Reader *r, const Byte *data, std::size_t n) {
    if (!r || !data || !n || r->end || r->limit || n > r->horizon) return 0;
    std::memcpy(r->text.data(),data,n);
    std::memcpy(r->text.data()+r->horizon,data,std::min(n,std::size_t(16)));
    for (Table &t : r->tables) t.index(data, Pos(n));
    r->end = Pos(n);
    return 1;
}

int reader_feed(Reader *r, const Byte *data, std::size_t n, Byte *output) {
    if (!r || !data || !output || n > std::numeric_limits<Pos>::max() - r->end
            || (r->limit && n > r->limit-r->journal.size())) return 0;
    for (std::size_t i = 0; i < n; ++i) r->push(data[i], output + i, n);
    return 1;
}
}
