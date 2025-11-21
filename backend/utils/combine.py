def combine_scores(emotions):
    combined = {"happy": 0, "sad": 0, "stress": 0, "tired": 0}

    for module in emotions:
        for k, v in module.items():
            combined[k] += v

    for k in combined:
        combined[k] /= len(emotions)

    return combined
