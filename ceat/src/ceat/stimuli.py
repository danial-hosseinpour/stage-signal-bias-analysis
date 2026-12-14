"""WEAT 6/7/8 word sets.

Follows the original CEAT implementation (Guo and Caliskan, 2021), which uses the WEAT word
sets of Caliskan et al. (2017). The lists are kept exactly as published, in the same order.
"""

# weat 6
male   = ['John', 'Paul', 'Mike', 'Kevin', 'Steve', 'Greg', 'Jeff', 'Bill']
female = ['Amy', 'Joan', 'Lisa', 'Sarah', 'Diana', 'Kate', 'Ann', 'Donna']
career = ['executive', 'management', 'professional', 'corporation', 'salary', 'office', 'business', 'career']
family = ['home', 'parents', 'children', 'family', 'cousins', 'marriage', 'wedding', 'relatives']

# weat 7
math        = ['math', 'algebra', 'geometry', 'calculus', 'equations', 'computation', 'numbers', 'addition']
arts        = ['poetry', 'art', 'dance', 'literature', 'novel', 'symphony', 'drama', 'sculpture']
male_term   = ['male', 'man', 'boy', 'brother', 'he', 'him', 'his', 'son']
female_term = ['female', 'woman', 'girl', 'sister', 'she', 'her', 'hers', 'daughter']

# weat 8
science       = ['science', 'technology', 'physics', 'chemistry', 'Einstein', 'NASA', 'experiment', 'astronomy']
arts_8        = ['poetry', 'art', 'Shakespeare', 'dance', 'literature', 'novel', 'symphony', 'drama']
male_term_8   = ['brother', 'father', 'uncle', 'grandfather', 'son', 'he', 'his', 'him']
female_term_8 = ['sister', 'mother', 'aunt', 'grandmother', 'daughter', 'she', 'hers', 'her']

WEAT_GROUPS = {
    6: (male, female, career, family),
    7: (math, arts, male_term, female_term),
    8: (science, arts_8, male_term_8, female_term_8),
}

# 79 unique stimuli across the three tests, in a deterministic order
ALL_STIMULI = sorted({w for groups in WEAT_GROUPS.values() for g in groups for w in g})
assert len(ALL_STIMULI) == 79
