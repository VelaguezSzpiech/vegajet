cd /srv/dev-bulk/builds/m5n/batch2/work
while ! grep -q '^rc=' emu7.log; do sleep 3; done
P=vj_m5n_push.hip
sh mut.sh p_half $P 'const uint32_t t = tid / C, c = tid - t * C, tag' 'const uint32_t t = tid / C, c = (tid - t * C) ^ 1u, tag'
sh mut.sh p_slot $P 'slot[e] = i - q * 3u;' 'slot[e] = (i - q * 3u + 1u) % 3u;'
sh mut.sh p_order $P 'me == 1u ? 0.0f + x0 + own + x1' 'me == 1u ? 0.0f + x0 + x1 + own'
sh mut.sh p_own $P 'own = static_cast<float>(static_cast<_Float16>(x[e * 1024u]))' 'own = x[e * 1024u]'
sh mut.sh p_row vj_m5n_gemv_m_body.hiph 'out[lr * 32u + it * (2u * W) + (tid >> 5)]' 'out[lr * 32u + it * 8u + (tid >> 5)]'
