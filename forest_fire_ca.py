import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


GRID_SIZE = 100
STEPS = 300
P_GROWTH = 0.02
F_LIGHTNING = 0.0005

# Estados das células
EMPTY = 0
TREE = 1
BURNING = 2


def initialize_grid(size, tree_density=0.5):
    return np.random.choice([EMPTY, TREE], size=(size, size), p=[1 - tree_density, tree_density])


def step(grid, p, f):
    new_grid = grid.copy()
    size = grid.shape[0]

    for i in range(size):
        for j in range(size):
            if grid[i, j] == BURNING:
                #Árvore em chamas vira espaço vazio
                new_grid[i, j] = EMPTY
            elif grid[i, j] == EMPTY:
                #Espaço vazio vira árvore com probabilidade p
                if np.random.rand() < p:
                    new_grid[i, j] = TREE
            elif grid[i, j] == TREE:
                #Árvore pega fogo se algum vizinho (von Neumann) estiver queimando ou espontaneamente por raio com probabilidade f
                neighbors = [
                    grid[(i - 1) % size, j],
                    grid[(i + 1) % size, j],
                    grid[i, (j - 1) % size],
                    grid[i, (j + 1) % size]
                ]
                if BURNING in neighbors or np.random.rand() < f:
                    new_grid[i, j] = BURNING

    return new_grid


def run_simulation():
    np.random.seed(42)
    grid = initialize_grid(GRID_SIZE)

    tree_counts = []
    burning_counts = []

    snapshots = {}

    for t in range(1, STEPS + 1):
        grid = step(grid, P_GROWTH, F_LIGHTNING)
        tree_counts.append(np.sum(grid == TREE) / (GRID_SIZE ** 2))
        burning_counts.append(np.sum(grid == BURNING) / (GRID_SIZE ** 2))

        if t in [50, 150, 300]:
            snapshots[t] = grid.copy()

    cmap = ListedColormap(['#1a1a1a', '#2e7d32', '#ff5722'])  # Vazio, Árvore, Fogo
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (t, snap) in zip(axes, snapshots.items()):
        ax.imshow(snap, cmap=cmap, vmin=0, vmax=2)
        ax.set_title(f'Time Step t = {t}', fontsize=12)
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('spatial_evolution.png', dpi=300)
    plt.close()

    fig, ax1 = plt.subplots(figsize=(10, 5))
    time = np.arange(1, STEPS + 1)

    ax1.set_xlabel('Time Steps (t)', fontsize=11)
    ax1.set_ylabel('Tree Density', color='#2e7d32', fontsize=11)
    ax1.plot(time, tree_counts, color='#2e7d32', label='Tree Density', linewidth=2)
    ax1.tick_params(axis='y', labelcolor='#2e7d32')

    ax2 = ax1.twinx()
    ax2.set_ylabel('Burning Density', color='#ff5722', fontsize=11)
    ax2.plot(time, burning_counts, color='#ff5722', label='Burning Density', alpha=0.8)
    ax2.tick_params(axis='y', labelcolor='#ff5722')

    plt.title('Temporal Dynamics of Forest Fire Cellular Automaton', fontsize=13)
    fig.tight_layout()
    plt.savefig('temporal_dynamics.png', dpi=300)
    plt.close()

    print("Simulação concluída! Imagens salvas: 'spatial_evolution.png' e 'temporal_dynamics.png'.")


if __name__ == "__main__":
    run_simulation()