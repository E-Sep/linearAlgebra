def pagerank(adj_matrix, damping=0.85, iterations=100):
    n = len(adj_matrix)

    rank = [1 / n] * n

    for _ in range(iterations):
        new_rank = [(1 - damping) / n] * n

        for j in range(n):
            out_degree = sum(adj_matrix[j])

            # no outgoing link
            if out_degree == 0:
                for i in range(n):
                    new_rank[i] += damping * rank[j] / n
            else:
                for i in range(n):
                    if adj_matrix[j][i] == 1:
                        new_rank[i] += damping * rank[j] / out_degree

        rank = new_rank

    return rank

# ------------------------
# Example Graph
# ------------------------

'''
matrix = [
    [0, 0, 0, 1], 
    [0, 0, 1, 1], 
    [1, 0, 0, 0],  
    [0, 0, 1, 0]   
]'''

matrix = [
    [0,1,1,0,0],
    [0,0,1,1,0],
    [1,0,0,0,0],
    [0,0,1,0,1],
    [1,0,0,0,0]
]

result = pagerank(matrix)

nodes = [chr(65 + i) for i in range(len(matrix))]

print("PageRank Results:\n")

for node, score in sorted(
        zip(nodes, result),
        key=lambda x: x[1],
        reverse=True):

    print(f"{node}: {score:.6f}")