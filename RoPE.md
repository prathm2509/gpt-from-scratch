I added RoPE to the multi-head attention in the GPT architecture I recreated. RoPE encodes each query and key with its absolute position, but when they interact, their dot product depends on the relative distance between their positions. Therefore, we do not need a separate learned position vector added to each token embedding.

For each attention head, d is the dimension of the query and key vectors. We divide each d-dimensional vector into d/2 pairs of coordinates. The rotation matrix is block-diagonal, with d/2 two-dimensional rotation blocks of this form:

[cos(angle)  -sin(angle)
 sin(angle)   cos(angle)]

Each pair has its own rotation speed, calculated as:

speed_i = 10000^(-2*i/d), where i is the pair index (0, 1, ..., d/2 - 1).

For a token at position m, the angle for pair i is:

angle_i = m * speed_i

The query at position m and the key at position n are rotated using their respective positions. For one coordinate pair, their dot product becomes:

q_rotated dot k_rotated
= (q1*k1 + q2*k2) * cos((m-n)*theta_i)
+ (q1*k2 - q2*k1) * sin((m-n)*theta_i)

This is how the relative distance (m-n) appears in the attention score. The score is not guaranteed to decrease for every larger distance, because sine and cosine oscillate. However, across the different pair frequencies, the contributions can increasingly cancel on average as the relative distance grows. Content still determines the final attention score.
