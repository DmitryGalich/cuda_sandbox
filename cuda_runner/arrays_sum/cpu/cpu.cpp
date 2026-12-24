#include "cpu.hpp"

namespace cpu
{
    void add_arrays(const std::vector<float> &a,
                    const std::vector<float> &b,
                    std::vector<float> &result)
    {
        const std::vector<float> *first = (a.size() >= b.size()) ? &a : &b;
        const std::vector<float> *second = (first == &a) ? &b : &a;

        result.resize(first->size(), 0.0f);

        for (auto i = 0; i < first->size(); ++i)
        {
            result.at(i) = first->at(i);

            if (i < second->size())
                result.at(i) += second->at(i);
        }
    }

} // namespace cpu
