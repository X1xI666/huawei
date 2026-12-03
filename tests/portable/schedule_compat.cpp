// Standalone host scheduler check, deliberately compilable with -std=c++11.
#include "../../op_kernel/concat_d_schedule.h"
#include <iostream>

int main()
{
    for (int64_t rowBytes = 1; rowBytes <= 4096; ++rowBytes) {
        int64_t expectedGcd = 1;
        for (int64_t divisor = 1; divisor <= 32; ++divisor) {
            if (rowBytes % divisor == 0 && 32 % divisor == 0) expectedGcd = divisor;
        }
        if (ConcatDPlan::Gcd(rowBytes, 32) != expectedGcd) return 1;
    }
    if (ConcatDPlan::Gcd(0, 32) != 32 || ConcatDPlan::Gcd(32, 0) != 32) return 2;
    ConcatDTilingData t;
    if (!ConcatDPlan::Build({3, 5}, 2, 1, 2, 1, 2, 64, 262144, t) ||
        t.mode != 1 || t.coreBytes != 32 || t.ubBytes != 64 || t.rowsPerTile != 2) return 3;
    if (!ConcatDPlan::Build({1, 7, 13}, 2, 1, 100003, 1, 4, 48, 262144, t) ||
        t.mode != 0 || t.coreBytes % 32 != 0) return 4;
    // Odd-byte rows exercise the least-common-multiple alignment in the row path.
    if (!ConcatDPlan::Build({1, 7, 13}, 2, 1, 100003, 1, 1, 48, 262144, t) ||
        t.mode != 1 || t.coreBytes % 32 != 0 || t.coreBytes % 21 != 0 ||
        (t.usedCores - 1) * t.coreBytes >= t.totalBytes) return 5;
    std::cout << "PASS: C++11 scheduler compatibility, 4096 GCD sizes and row/core alignment\n";
}
