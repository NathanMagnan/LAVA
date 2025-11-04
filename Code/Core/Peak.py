import numpy as np

def get_max_1D(f, args_for_f, min = 10**0, max = 10**3):
    # First we try to find the max with a crude screening
    lower_bound = min
    upper_bound = max
    Crude_screening = np.logspace(np.log10(min), np.log10(max), 25, endpoint = True)

    highest_value = -np.inf
    record_holder = None
    for i in range(25):
        x = Crude_screening[i]
        value = f(x, *args_for_f)

        if (value > highest_value):
            highest_value = value
            record_holder = i
    
    # Then we refine the screening in the area where the peak is
    if (record_holder > 0):
        lower_bound = Crude_screening[record_holder - 1]
    else:
        lower_bound = Crude_screening[0]
    
    if (record_holder < 24):
        upper_bound = Crude_screening[record_holder + 1]
    else:
        upper_bound = Crude_screening[24]
    
    Fine_screening = np.linspace(lower_bound, upper_bound, 25, endpoint = True)
    
    highest_value = -np.inf
    record_holder = None
    for i in range(25):
        x = Fine_screening[i]
        value = f(x, *args_for_f)

        if (value > highest_value):
            highest_value = value
            record_holder = x
            
    return record_holder, highest_value


def get_peak_1D(f, args_for_f, min = 1.0, max = 1000.0):
    # First we try to find the peak with a crude screening
    lower_bound = min
    upper_bound = max
    Crude_screening = np.logspace(np.log10(min), np.log10(max), 25, endpoint = True)

    memory_value_2 = -np.inf
    memory_value_1 = -np.inf
    for i in range(25):
        x = Crude_screening[i]
        value = f(x, *args_for_f)

        if ((memory_value_1 > memory_value_2) and (memory_value_1 > value)):
            if (i >= 2):
                lower_bound = Crude_screening[i - 2]
            upper_bound = Crude_screening[i]
        
        memory_value_2 = memory_value_1
        memory_value_1 = value
    
    # Then we refine the screening in the area where the peak is
    Fine_screening = np.linspace(lower_bound, upper_bound, 25, endpoint = True)
    
    highest_value = -np.inf
    record_holder = None
    for i in range(25):
        x = Fine_screening[i]
        value = f(x, *args_for_f)

        if (value > highest_value):
            highest_value = value
            record_holder = x
            
    return record_holder, highest_value