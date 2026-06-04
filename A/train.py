import os
import time
import json
import pickle
import hashlib
from collections import deque
import numpy as np
import gym

# Снижаем лимит, чтобы train.py отрабатывал за 3-5 минут.
# 500 000 состояний - это отличный эндшпиль, который не вызовет TL.
MAX_PDB_SIZE = 500_000

def state_key(state):
    return json.dumps(gym.to_jsonable(state), sort_keys=True, separators=(',', ':'))

def fast_hash(sk):
    return hashlib.md5(sk.encode()).digest()[:8]

def check_gf2(env):
    env.reset()
    actions = env.valid_actions()
    if not actions: 
        return False
    encoded_acts = env.encode_actions(actions)
    if all(t == 2 for t in encoded_acts.get('action_types', [])):
        return True
    return False

def build_gf2(env):
    env.reset()
    s0 = env.get_state()
    obs0 = env.encode_state(s0)
    v0 = np.array(obs0['content_values'], dtype=np.int8)
    
    actions = env.valid_actions()
    A = []
    for a in actions:
        env.set_state(s0)
        env.step(a)
        v = np.array(env.encode_state(env.get_state())['content_values'], dtype=np.int8)
        A.append((v ^ v0) & 1)
        
    A = np.column_stack(A)
    return A, actions, v0

def build_pdb(env, time_limit):
    start_time = time.time()
    env.reset()
    solved_state = env.get_state()
    solved_k = state_key(solved_state)
    
    pdb = {fast_hash(solved_k): 0}
    queue = deque([(solved_state, 0)])
    
    max_depth = 0
    expanded = 0
    
    while queue:
        if len(pdb) >= MAX_PDB_SIZE:
            print(f"Reached MAX_PDB_SIZE ({MAX_PDB_SIZE}). Safe stop.")
            break
            
        # Проверяем время чаще (каждые 1000 узлов), чтобы не словить TL
        if expanded % 1000 == 0:
            if time.time() - start_time > time_limit:
                print("Reached time limit in train.py. Safe stop.")
                break
                
        state, depth = queue.popleft()
        max_depth = max(max_depth, depth)
        
        env.set_state(state)
        actions = env.valid_actions()
        for a in actions:
            env.set_state(state)
            env.step(a)
            ns = env.get_state()
            nsk = state_key(ns)
            hk = fast_hash(nsk)
            
            if hk not in pdb:
                pdb[hk] = depth + 1
                queue.append((ns, depth + 1))
        expanded += 1
        
    return pdb, max_depth

def main():
    # Жестко ограничиваем train.py 40 минутами (2400 сек), даже если система дает больше
    time_limit = min(int(os.environ.get("TRAIN_TIME_LIMIT", 2400)), 2400)
    start_time = time.time()
    
    env = gym.make_env()
    
    if check_gf2(env):
        print("Detected GF(2) puzzle (Lights Out type)!")
        A, actions, v0 = build_gf2(env)
        with open("gf2.pkl", "wb") as f:
            pickle.dump((A, actions, v0), f)
        with open("meta.json", "w") as f:
            json.dump({"type": "gf2"}, f)
    else:
        print("Detected permutation puzzle. Building Pattern Database (BFS)...")
        # Оставляем 2 минуты на сохранение файлов
        pdb_time_limit = time_limit - (time.time() - start_time) - 120
        pdb, max_depth = build_pdb(env, pdb_time_limit)
        print(f"PDB built with {len(pdb)} states, max depth {max_depth}")
        with open("pdb.pkl", "wb") as f:
            pickle.dump(pdb, f)
        with open("meta.json", "w") as f:
            json.dump({"type": "search", "max_depth": max_depth}, f)

if __name__ == "__main__":
    main()