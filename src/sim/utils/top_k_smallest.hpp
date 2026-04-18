#pragma once

#include <cstdint>

namespace madsimple {
namespace utils {

// Keeps the K stored elements with the K smallest sort keys (e.g. distance),
// using a binary max-heap on the key. Payload type T is arbitrary; ordering
// uses only `sort_key` — no semantics beyond comparing scalar keys.
template <typename T, int32_t Capacity>
class TopKSmallest {
public:
    void clear() { n_ = 0; }

    bool empty() const { return n_ == 0; }

    int32_t size() const { return n_; }

    // Insert or replace-worst when this key is among the K smallest seen.
    void offer(const T &v, float sort_key)
    {
        if (n_ < Capacity) {
            vals_[n_]      = v;
            sort_keys_[n_] = sort_key;
            sift_up(n_);
            ++n_;
        } else if (sort_key < sort_keys_[0]) {
            vals_[0]      = v;
            sort_keys_[0] = sort_key;
            sift_down(0);
        }
    }

    float sort_key(int32_t i) const { return sort_keys_[i]; }

    // Ascending order by sort_key (K is small; insertion sort).
    void sort_by_key_ascending()
    {
        for (int32_t a = 1; a < n_; ++a) {
            T v         = vals_[a];
            float key_k = sort_keys_[a];
            int32_t b   = a - 1;
            while (b >= 0 && sort_keys_[b] > key_k) {
                vals_[b + 1]      = vals_[b];
                sort_keys_[b + 1] = sort_keys_[b];
                --b;
            }
            vals_[b + 1]      = v;
            sort_keys_[b + 1] = key_k;
        }
    }

    const T &operator[](int32_t i) const { return vals_[i]; }

    T &operator[](int32_t i) { return vals_[i]; }

private:
    void sift_up(int32_t i)
    {
        while (i > 0) {
            int32_t p = (i - 1) / 2;
            if (sort_keys_[p] >= sort_keys_[i]) {
                break;
            }
            swap_at(i, p);
            i = p;
        }
    }

    void sift_down(int32_t i)
    {
        for (;;) {
            int32_t l = 2 * i + 1;
            int32_t r = l + 1;
            int32_t m = i;
            if (l < n_ && sort_keys_[l] > sort_keys_[m]) {
                m = l;
            }
            if (r < n_ && sort_keys_[r] > sort_keys_[m]) {
                m = r;
            }
            if (m == i) {
                break;
            }
            swap_at(i, m);
            i = m;
        }
    }

    void swap_at(int32_t a, int32_t b)
    {
        T t      = vals_[a];
        vals_[a] = vals_[b];
        vals_[b] = t;
        float tk       = sort_keys_[a];
        sort_keys_[a]  = sort_keys_[b];
        sort_keys_[b]  = tk;
    }

    T vals_[Capacity];
    float sort_keys_[Capacity];
    int32_t n_ = 0;
};

}  // namespace utils
}  // namespace madsimple
