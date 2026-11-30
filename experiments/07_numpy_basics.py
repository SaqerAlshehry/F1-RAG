import numpy as np        # "np" is the standard short name everyone uses

# # --- Idea 1: list vs array ---
# a_list = [1, 2, 3]
# a = np.array([1, 2, 3])   # list → array

# print(a_list * 2)   # a list repeats itself
# print(a * 2)        # an array multiplies every number

# b = np.array([10, 20, 30])
# print(a + b)        # element by element
# print(a * b)        # element by element

# # --- Idea 2: dot product, length, cosine ---
# print(np.sum(a * b))        # multiply, then add up
# print(np.dot(a, b))         # same thing, one step
# print(np.linalg.norm(a))    # length of a


# def cosine(x, y):
#     return np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))


# print(cosine(a, b))                       # b = a × 10
# print(cosine(a, np.array([3, 2, 1])))     # same numbers, different order
# print(cosine(a, np.array([-1, -2, -3])))  # a flipped


# --- Idea 3: one question vs many chunks ---
chunk_vectors = np.array([
    [1, 0, 0],     # chunk 0
    [0.9, 0.1, 0], # chunk 1
    [0, 0, 1],     # chunk 2
])
question = np.array([1, 0, 0])

print(chunk_vectors.shape)          # (3, 3)
scores = chunk_vectors @ question
print(scores)
print(np.argsort(scores)[::-1])     # best first