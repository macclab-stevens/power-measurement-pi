"""Exploratory structural-coverage fallback, separate from the frozen R10 model.

No fitting or test outcomes enter this rule. It does not confer a coverage
guarantee on the mixture of the two separately calibrated predictors.
"""
import numpy as np
from operator_features import CLASSES


def unsupported_classes(training, query):
    unseen=[name for name in CLASSES if not (training[f'op_{name}_calls']>0).any()]
    reasons=[';'.join(name for name in unseen if row[f'op_{name}_calls']>0)
             for _,row in query.iterrows()]
    return np.array([bool(s) for s in reasons]),reasons


def route(training, query, estimates):
    """Use the complete baseline point prediction if an op class is unsupported.

    Call r10_models.register_families before loading/predicting with R10 models,
    as the frozen fitting entry point does. Intervals need a separate assessment.
    """
    flags,reasons=unsupported_classes(training,query)
    output={method:{target:np.array(values,copy=True) for target,values in targets.items()}
            for method,targets in estimates.items()}
    for target in output['candidate']:
        output['candidate'][target][flags]=output['baseline'][target][flags]
    return output,flags,reasons
