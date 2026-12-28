"""Component switches for matched Pair controls."""
import copy

VARIANTS = ('no_causal_loss', 'no_cam', 'no_backdoor', 'no_target_randomization')


def apply_ablation(base, variant):
    """Same intervention/removal switches as BindingDB; never reset other weights."""
    c = copy.deepcopy(base)
    if variant in ('no_cam', 'no_backdoor'):
        component = 'cam' if variant == 'no_cam' else 'backdoor'
        c['use_'+component] = False
        for section in ('module_switches', 'ablation'):
            c.setdefault(section, {})[component] = False
        c.setdefault('debiasing', {})['use_'+component] = False
    elif variant == 'no_causal_loss':
        c.setdefault('loss', {})['causal_loss_weight'] = 0.
        c.setdefault('trainer', {})['causal_loss_weight'] = 0.
    elif variant == 'no_target_randomization':
        c['use_randomization'] = False
        c.setdefault('randomization', {})['enabled'] = False
        for section in ('module_switches', 'ablation'):
            c.setdefault(section, {})['target_randomization'] = False
    else:
        raise ValueError(variant)
    return c
