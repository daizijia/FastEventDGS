import numpy as np
import random

def generate_paris(num_pairs, interval_range, length, keep_uni = True):
    pairs = []
    if not keep_uni:
        for _ in range(num_pairs):
            start = np.random.randint(0, length-1)  # Random start value
            interval = np.random.randint(interval_range[0], interval_range[1])  # Random interval between 10 and 40
            # Ensure start + interval < n
            while start + interval >= length:
                start = np.random.randint(0, length-1)  # Re-generate start if condition is violated
                interval = np.random.randint(interval_range[0], interval_range[1])  # Re-generate interval
            pairs.append([start, interval])
    else:
        step = length / (num_pairs)
        tmp = np.random.randint(interval_range[0], interval_range[1])
        pairs=[[0, np.random.randint(interval_range[0], interval_range[1])],
               [length-tmp-1, tmp]] # keep first and last frame
        for i in range(num_pairs-1):
            start = np.random.randint(i * step, (i+1) * step)  # start in sequence
            interval = np.random.randint(interval_range[0], interval_range[1])  # Random interval between 10 and 40
            # Ensure start + interval < n
            while start + interval >= length-1:
                start = np.random.randint(0, length-1)
                interval = np.random.randint(interval_range[0], interval_range[1])
            pairs.append([start, interval])
        random.shuffle(pairs)
    return pairs

def adaptive_sample(num_pairs, range_time, range_event, event_ts):
    """Sample consider both time and event number"""
    max_ts = event_ts[-1]
    min_ts = event_ts[0]
    step_time = max_ts / num_pairs
    step_event = len(event_ts) / num_pairs
    pairs = []
    for i in range(num_pairs):
        start_time = np.random.randint(min_ts, max_ts-1)
        start_time_index = np.searchsorted(event_ts, start_time)

        interval_time = np.random.randint(range_time[0], range_time[1]) # make it to index

        while event_ts[start_time_index] + interval_time >= max_ts-1:
            start_time_index = np.random.randint(0, len(event_ts)-1)
            interval_time = np.random.randint(range_time[0], range_time[1])
        end_time_index = np.searchsorted(event_ts[start_time_index:], event_ts[start_time_index] + interval_time)
        interval_time_index = end_time_index
        pairs.append([start_time_index, interval_time_index])
        
    random.shuffle(pairs)
    return pairs

