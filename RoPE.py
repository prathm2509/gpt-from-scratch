import torch

q = torch.tensor([
    [1., 2., 3., 4.],
    [5., 6., 7., 8.],
    [9., 10., 11., 12.],
    [13., 14., 15., 16.]
])

k = torch.tensor([
    [1., 0., 0., 1.],
    [0., 1., 1., 0.],
    [1., 1., 0., 0.],
    [0., 0., 1., 1.]
])

v = torch.tensor([
    [1., 2., 3., 4.],
    [5., 6., 7., 8.],
    [9., 10., 11., 12.],
    [13., 14., 15., 16.]
])

d = 4
N = q.shape[0] #number of tokens in the sequence
theta = 10000.0
positions=torch.arange(N)

def rotation_matrix(position, d, base_theta=10000.0):
    #function to create rotation matrix for a given position and dimension
    #divide the embedding dimensions into pairs, basically d/2 pairs
    #calculate the rotation speed for each pair using this formula = theta^(-2i/d); where i is the pair index (0,1,2.....d/2-1)
    #later multiply this rotation speed with the position of the token in the sequence to get the actual angle
    assert d%2==0 #dimensions must be even
    R = torch.eye(d)
    for i in range(d//2):
        angle = position * (base_theta ** (-2*i/d))
        R[2*i, 2*i] = torch.cos(angle)
        R[2*i, 2*i + 1] = -(torch.sin(angle))
        R[2*i + 1, 2*i] = torch.sin(angle)
        R[2*i + 1, 2*i + 1] = torch.cos(angle)
    return R

print(rotation_matrix(positions[2], d, theta))     

q_rotated = torch.stack([
    rotation_matrix(position, d, theta) @ q[i]
    for i, position in enumerate(positions)
])

k_rotated = torch.stack([
    rotation_matrix(position, d, theta) @ k[i]
    for i, position in enumerate(positions)
])

base_scores = q @ k.T / (d ** 0.5)
rope_scores = q_rotated @ k_rotated.T / (d ** 0.5)

print("Base scores:\n", base_scores)
print("RoPE scores:\n", rope_scores)

base_weights = torch.softmax(base_scores, dim=-1)
rope_weights = torch.softmax(rope_scores, dim=-1)

print("Base attention weights:\n", base_weights)
print("RoPE attention weights:\n", rope_weights)


#testing out with linear attention
def elu(x):
    return torch.where(x>0, x, torch.exp(x) - 1)

q_features = elu(q_rotated) + 1
k_features = elu(k_rotated) + 1

linear_attention_scores = q_features @ k_features.T
linear_weights = linear_attention_scores / linear_attention_scores.sum(dim=-1, keepdim=True)
print("Linear attention kernel weights:\n", linear_weights)


