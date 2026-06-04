import os
import time
import json
import csv
import pickle
import hashlib
import heapq
from multiprocessing import Pool
import numpy as np
import gym

# Жесткий лимит узлов для быстрого фейла, если зашли в тупик
MAX_ASTAR_NODES = 50_000  

def state_key(state):
    return json.dumps(gym.to_jsonable(state), sort_keys=True, separators=(',', ':'))

def fast_hash(sk):
    return hashlib.md5(sk.encode()).digest()[:8]

def solve_gf2_instance(A, actions, v0, env, state):
    obs = env.encode_state(state)
    v = np.array(obs['content_values'], dtype=np.int8)
    b = (v ^ v0) & 1
    
    M = np.hstack([A, b.reshape(-1, 1)]).astype(np.int8)
    m, n = A.shape
    
    pivot_cols = []
    r = 0
    for c in range(n):
        pivot = -1
        for i in range(r, m):
            if M[i, c]:
                pivot = i
                break
        if pivot == -1: continue
        M[[r, pivot]] = M[[pivot, r]]
        for i in range(m):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        pivot_cols.append(c)
        r += 1
        
    x = np.zeros(n, dtype=int)
    r = 0
    for c in pivot_cols:
        x[c] = M[r, -1]
        r += 1
        
    if np.any((A @ x) % 2 != b):
        return None
        
    return [actions[i] for i in range(n) if x[i]]

def precompute_targets(env):
    env.reset()
    obs = env.encode_state(env.get_state())
    pos = obs['positions']
    tv = obs['target_values']
    tt = obs['target_types']
    
    targets = {}
    for p, v, t in zip(pos, tv, tt):
        if t == 0: continue
        key = (t, v)
        if key not in targets:
            targets[key] = []
        targets[key].append(p)
    return targets

def geometric_heuristic(obs, targets):
    pos = obs['positions']
    cv = obs['content_values']
    ct = obs['content_types']
    
    dist = 0.0
    for p, v, t in zip(pos, cv, ct):
        if t == 0: continue
        key = (t, v)
        if key in targets:
            min_d = min(abs(p[0]-tp[0]) + abs(p[1]-tp[1]) + abs(p[2]-tp[2]) for tp in targets[key])
            dist += min_d
    return dist

g_meta = {}
g_pdb = {}
g_A = None
g_actions = None
g_v0 = None

def load_globals():
    global g_meta, g_pdb, g_A, g_actions, g_v0
    with open("meta.json", "r") as f:
        g_meta = json.load(f)
    if g_meta.get("type") == "gf2":
        with open("gf2.pkl", "rb") as f:
            g_A, g_actions, g_v0 = pickle.load(f)
    else:
        with open("pdb.pkl", "rb") as f:
            g_pdb = pickle.load(f)

g_env = None
g_targets = None
g_max_depth = 0

def init_worker():
    global g_env, g_targets, g_max_depth
    g_env = gym.make_env()
    if g_meta.get("type") == "search":
        g_targets = precompute_targets(g_env)
        g_max_depth = g_meta.get("max_depth", 0)

def solve_worker(args):
    instance_id, state, time_limit = args
    
    # Оборачиваем ВСЁ в try-except, чтобы один битый пример не повесил весь Pool
    try:
        if g_meta.get("type") == "gf2":
            path = solve_gf2_instance(g_A, g_actions, g_v0, g_env, state)
            return instance_id, path
            
        start_time = time.time()
        start_k = state_key(state)
        g_env.reset()
        solved_k = state_key(g_env.get_state())
        
        if start_k == solved_k:
            return instance_id, []
            
        open_set = []
        counter = 0
        
        def get_h(st, sk):
            hk = fast_hash(sk)
            if hk in g_pdb:
                return g_pdb[hk]
            obs = g_env.encode_state(st)
            # Умножаем на 1000.0! Это делает поиск СВЕРХЖАДНЫМ.
            # Он мгновенно ныряет в глубину, не тратя время на ширину.
            return g_max_depth + geometric_heuristic(obs, g_targets) * 1000.0
            
        h0 = get_h(state, start_k)
        heapq.heappush(open_set, (h0, counter, 0, start_k, state))
        
        g_score = {start_k: 0}
        parents = {start_k: (None, None)}
        expanded = 0
        
        while open_set:
            if expanded >= MAX_ASTAR_NODES or (time.time() - start_time > time_limit):
                break
                
            f, _, g, sk, st = heapq.heappop(open_set)
            
            if g > g_score.get(sk, float('inf')):
                continue
                
            if sk == solved_k:
                path = []
                curr = sk
                while parents[curr][0] is not None:
                    p, a = parents[curr]
                    path.append(a)
                    curr = p
                return instance_id, path[::-1]
                
            g_env.set_state(st)
            actions = g_env.valid_actions()
            
            for a in actions:
                g_env.set_state(st)
                g_env.step(a)
                ns = g_env.get_state()
                nsk = state_key(ns)
                
                tentative_g = g + 1
                if tentative_g < g_score.get(nsk, float('inf')):
                    g_score[nsk] = tentative_g
                    parents[nsk] = (sk, a)
                    
                    h = get_h(ns, nsk)
                    counter += 1
                    heapq.heappush(open_set, (tentative_g + h, counter, tentative_g, nsk, ns))
                    
            expanded += 1
                    
        return instance_id, None
    except Exception as e:
        # Если произошла любая ошибка, возвращаем None, чтобы не зависнуть
        return instance_id, None

def main():
    start_time = time.time()
    
    try:
        load_globals()
    except Exception as e:
        print(f"Failed to load globals: {e}")
        global g_meta, g_pdb
        g_meta = {"type": "search", "max_depth": 0}
        g_pdb = {}
            
    instances = []
    with open("input_states.jsonl", "r") as f:
        for line in f:
            if line.strip():
                instances.append(json.loads(line))
                
    num_instances = len(instances)
    cores = min(8, os.cpu_count() or 1)
    
    # ДИНАМИЧЕСКИЙ РАСЧЕТ ВРЕМЕНИ
    # На 1000 задач дается 25 минут. Мы берем 23 минуты (1380 сек) для безопасности.
    # Если в файле 300 задач (Public), скрипт выделит ~7 минут.
    # Если 700 задач (Private), скрипт выделит ~16 минут.
    total_allowed_time = (num_instances / 1000.0) * 1380 
    time_per_instance = (total_allowed_time * cores) / max(1, num_instances)
    
    worker_args = [(inst["instance_id"], inst["state"], time_per_instance) for inst in instances]
    
    with open("output_actions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["instance_id", "actions"])
        f.flush()
        
        # chunksize=10 ускоряет работу, maxtasksperchild=10 очищает память
        with Pool(cores, initializer=init_worker, maxtasksperchild=10) as pool:
            for iid, path in pool.imap_unordered(solve_worker, worker_args, chunksize=10):
                if path is None:
                    writer.writerow([iid, ""])
                else:
                    writer.writerow([iid, " ".join(path)])
                f.flush()

if __name__ == "__main__":
    main()