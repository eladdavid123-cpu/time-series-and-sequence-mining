from spmf import Spmf


def _element_matches(element, pattern_item):
    """Return True if a sequence element contains or matches pattern_item."""
    if isinstance(pattern_item, (tuple, set, list)):
        if isinstance(element, (tuple, set, list)):
            return set(pattern_item).issubset(set(element))
        return False

    if isinstance(element, (tuple, set, list)):
        return pattern_item in element
    return element == pattern_item


def count_item_occurrences(sequence, pattern):
    """Count occurrences of a single item or itemset across elements in a sequence."""
    return sum(1 for element in sequence if _element_matches(element, pattern))


def count_sequence_pattern_occurrences(sequence, pattern_list):
    """Count non-overlapping occurrences of an ordered pattern list within a sequence."""
    if not pattern_list:
        return 0

    matches = 0
    step_idx = 0
    target_len = len(pattern_list)

    for element in sequence:
        if _element_matches(element, pattern_list[step_idx]):
            step_idx += 1
            if step_idx == target_len:
                matches += 1
                step_idx = 0

    return matches


def horizontal_support(sequences, pattern):
    """Return {sequence_index_1_based: occurrence_count} for each sequence."""
    hs_dict = {}
    for idx, sequence in enumerate(sequences, start=1):
        if isinstance(pattern, list):
            hs_dict[idx] = count_sequence_pattern_occurrences(sequence, pattern)
        else:
            hs_dict[idx] = count_item_occurrences(sequence, pattern)
    return hs_dict


def vertical_support(sequences, pattern):
    """Return how many sequences contain the given pattern at least once."""
    support = 0
    for sequence in sequences:
        if isinstance(pattern, list):
            occurrences = count_sequence_pattern_occurrences(sequence, pattern)
        else:
            occurrences = count_item_occurrences(sequence, pattern)
        if occurrences > 0:
            support += 1
    return support


def run_spmf_pattern_mining(
    input_file,
    output_file,
    spmf_bin_dir,
    min_support=0.3,
    algorithm="SPADE",
):
    """Run an SPMF sequential pattern algorithm on a formatted sequence file."""
    spmf = Spmf(
        algorithm,
        input_filename=input_file,
        output_filename=output_file,
        arguments=[min_support],
        spmf_bin_location_dir=spmf_bin_dir,
    )
    spmf.run()
    return spmf.to_pandas_dataframe(pickle=False)
