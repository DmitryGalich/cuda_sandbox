#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <span>
#include <type_traits>
#include <vector>

namespace cpu
{
    template <typename T>
    concept Addable = requires(T a, T b) {
        { a + b } -> std::convertible_to<T>;
    };

    template <Addable T>
    std::vector<T> sum_arrays(const std::span<const T> a,
                              const std::span<const T> b)
    {
        const auto [larger, smaller] = (a.size() >= b.size()) ? std::pair{a, b} : std::pair{b, a};

        const std::size_t max_sz = larger.size();
        const std::size_t min_sz = smaller.size();

        std::vector<T> result;

        if constexpr (std::is_trivial_v<T>)
        {
            result.resize(max_sz);

            T *__restrict dst = result.data();
            const T *__restrict src1 = larger.data();
            const T *__restrict src2 = smaller.data();

            for (std::size_t i = 0; i < min_sz; ++i)
            {
                dst[i] = src1[i] + src2[i];
            }

            if (max_sz > min_sz)
            {
                std::memcpy(dst + min_sz, src1 + min_sz, (max_sz - min_sz) * sizeof(T));
            }
        }
        else
        {
            result.assign(larger.begin(), larger.end());
            for (std::size_t i = 0; i < min_sz; ++i)
            {
                result[i] += smaller[i];
            }
        }

        return result;
    }
}