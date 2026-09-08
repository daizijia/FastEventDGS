import numpy as np

def get_event_list(events, timestamps, dynamic_mask = None):
    event_list = []
    event_ts = events[:, 0].detach().cpu().numpy()
    former_index = 0
    for i in range(timestamps.shape[0]-1):
        index = np.searchsorted(event_ts, timestamps[i+1])
        current_events = events[former_index:index,:]
        if dynamic_mask is not None:
            assert dynamic_mask.shape[0] == events.shape[0]
            current_dynamic_mask = dynamic_mask[former_index:index]
            valid_mask = ~current_dynamic_mask
            current_events = current_events[valid_mask]
        event_list.append(current_events)
        former_index = index
        
    return event_list
