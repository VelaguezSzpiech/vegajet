s=open('r64.hip').read()
s=s.replace('''    #pragma unroll
    for (int c = 0; c < 11; ++c) __builtin_memcpy(d + 4 * c, w + 1024 * c + (tid << 4), 16);''','''    #pragma unroll
    for (int c = 0; c < 11; ++c) {          // header first: every sum needs it; volatile keeps the order
        typedef uint32_t V4 __attribute__((ext_vector_type(4)));
        const V4 v = *(const volatile V4 __attribute__((address_space(1)))*)(w + 1024 * c + (tid << 4));
        const int at = c ? 4 * (c - 1) : 40; d[at] = v.x; d[at + 1] = v.y; d[at + 2] = v.z; d[at + 3] = v.w;
    }''')
open('r64b.hip','w').write(s)
