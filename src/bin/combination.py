import numpy as np


def combined(basic, sbfs, kbsf):

    # assert len(basic) == len(sbfs) == len(kbsf) == len(kf) == len(vf)
    assert len(basic) == len(sbfs) == len(kbsf)

    sum_predictions = np.array([basic, sbfs, kbsf]).sum(axis=0)
    sum_predictions = [1 if sp >= 2 else 0 for sp in sum_predictions]

    return sum_predictions


def confidence(probabilities, threshold=0.5):

    K = probabilities.shape[0]

    if K == 2:
        ecg = probabilities[0]
        ppg = probabilities[1]

        sum_confidence = np.array([ecg, ppg]).sum(axis=0)
        mean_confidence = [(conf/K) for conf in sum_confidence]
        predictions = [1 if cm >= threshold else 0 for cm in mean_confidence]

        return predictions

    if K == 3:
        ecg = probabilities[0]
        ppg = probabilities[1]
        ippg = probabilities[2]

        sum_confidence = np.array([ecg, ppg, ippg]).sum(axis=0)
        mean_confidence = [(conf/K) for conf in sum_confidence]
        predictions = [1 if cm >= threshold else 0 for cm in mean_confidence]

        return predictions

    if K == 4:
        ecg = probabilities[0]
        ppg = probabilities[1]
        ippg = probabilities[2]
        bcg = probabilities[3]

        sum_confidence = np.array([ecg, ppg, ippg, bcg]).sum(axis=0)
        mean_confidence = [(conf/K) for conf in sum_confidence]

        predictions = [1 if cm >= threshold else 0 for cm in mean_confidence]

        return predictions


def voter(classifications):

    if classifications.shape[0] == 2:  # only this for E-Scooter ------------
        ecg = classifications[0]
        ppg = classifications[1]

        ecg = [int(round(pr[0])) for pr in ecg]
        ppg = [int(round(pr[0])) for pr in ppg]

        counted_votes = np.array([ecg, ppg]).sum(axis=0)

        # vote=0 ==> y=0
        y0 = np.where(counted_votes == 0)[0]
        counted_votes[y0] = 0

        # vote=1(draw) ==> y=1
        y1 = np.where(counted_votes == 1)[0]
        counted_votes[y1] = 1

        # vote=2 ==> y=1
        y1 = np.where(counted_votes == 2)[0]
        counted_votes[y1] = 1

        return counted_votes

    elif classifications.shape[0] == 3:
        ecg = classifications[0]
        ppg = classifications[1]
        ippg = classifications[2]

        ecg = [int(round(pr[0])) for pr in ecg]
        ppg = [int(round(pr[0])) for pr in ppg]
        ippg = [int(round(pr[0])) for pr in ippg]

        counted_votes = np.array([ecg, ppg, ippg]).sum(axis=0)

        # vote=0 ==> y=0
        y0 = np.where(counted_votes == 0)[0]
        counted_votes[y0] = 0

        # vote=1 ==> y=0
        y0 = np.where(counted_votes == 1)[0]
        counted_votes[y0] = 1

        # vote=2 ==> y=1
        y1 = np.where(counted_votes == 2)[0]
        counted_votes[y1] = 1

        # vote=3 ==> y=1
        y1 = np.where(counted_votes == 3)[0]
        counted_votes[y1] = 1

        return counted_votes

    elif classifications.shape[0] == 4:
        ecg = classifications[0]
        ppg = classifications[1]
        ippg = classifications[2]
        bcg = classifications[3]

        ecg = [int(round(pr[0])) for pr in ecg]
        ppg = [int(round(pr[0])) for pr in ppg]
        ippg = [int(round(pr[0])) for pr in ippg]
        bcg = [int(round(pr[0])) for pr in bcg]

        counted_votes = np.array([ecg, ppg, ippg, bcg]).sum(axis=0)

        # vote=0 ==> y=0
        y0 = np.where(counted_votes == 0)[0]
        counted_votes[y0] = 0

        # vote=1 ==> y=0
        y0 = np.where(counted_votes == 1)[0]
        counted_votes[y0] = 1

        # vote=2(draw) ==> y=1
        y1 = np.where(counted_votes == 2)[0]
        counted_votes[y1] = 1

        # vote=3 ==> y=1
        y1 = np.where(counted_votes == 3)[0]
        counted_votes[y1] = 1

        # vote=4 ==> y=1
        y1 = np.where(counted_votes == 4)[0]
        counted_votes[y1] = 1

        return counted_votes





