import pandas as pd
from scipy.signal import savgol_filter
import plotly.graph_objects as go
import numpy as np
import pysam
import plotly.io as pio
import collections
import io
from PyPDF2 import PdfFileMerger
import plotly.express as px
from plotly.subplots import make_subplots

pio.templates.default = "simple_white"


def binerize_mod_call(call, min_prob=0.5, max_prob=0.5):
    prob = call / 255
    if prob < min_prob:
        return 0
    elif prob > max_prob:
        return 1
    else:
        return -1


def overlaps(a, b):
    """
    Return the amount of overlap, in bp
    between a and b.
    If >0, the number of bp of overlap
    If 0,  they are book-ended.
    If <0, the distance in bp between them
    """

    return min(a[1], b[1]) - max(a[0], b[0])


def calc_freq(dict_per_read_mod, start, end):
    # print(dict_per_read_mod)
    df = pd.DataFrame.from_dict(
        {k: v[2] for k, v in dict_per_read_mod.items()}, orient="index"
    )
    df = df[df.columns[df.columns.isin(range(start, end))]]
    df = df.reindex(sorted(df.columns), axis=1)

    freq = {"x": [], "y": []}
    freq_smooth = {"x": [], "y": []}
    for pos in df.columns:
        count = df[pos].value_counts(dropna=True).to_dict()
        if 0 not in count.keys():
            count[0] = 0
        if 1 not in count.keys():
            count[1] = 0
        if (count[0] + count[1]) <= 3:
            continue
        perc_meth = count[1] * 100 / (count[0] + count[1])
        freq["x"].append(pos)
        freq["y"].append(perc_meth)
    # print(freq["y"])

    #     freq_smooth["y"] = lowess(freq["y"], freq["x"], frac=0.1,return_sorted=False)
    length = len(freq["y"])

    # For very small datasets, don't smooth
    if length < 3:
        freq_smooth["y"] = freq["y"]
        freq_smooth["x"] = freq["x"]
        return freq, freq_smooth

    # Choose window and polynomial order based on data length
    if length <= 5:
        window = 3
        poly = 1
    elif (length > 5) & (length <= 20):
        window = min(5, length if length % 2 == 1 else length - 1)
        poly = min(3, window - 1)
    elif (length > 20) & (length <= 50):
        window = min(19, length if length % 2 == 1 else length - 1)
        poly = min(3, window - 1)
    else:
        window = min(51, length if length % 2 == 1 else length - 1)
        poly = min(3, window - 1)

    # Ensure window is odd and less than or equal to length
    if window % 2 == 0:
        window = min(window - 1, length)
    if window > length:
        window = length if length % 2 == 1 else length - 1
    if window < 3:
        window = 3
    if window <= poly:
        poly = window - 1

    freq_smooth["y"] = savgol_filter(freq["y"], window, poly)
    freq_smooth["x"] = freq["x"]
    return freq, freq_smooth


def queue_reads_plotly(dict_per_read_mod):

    sorted_mod = dict(
        sorted(dict_per_read_mod.items(), key=lambda e: e[1][0], reverse=True)
    )
    i = 0
    plot_dict = {}

    for k, v in sorted_mod.items():

        if len(plot_dict) == 0:

            plot_dict[i] = [(k, v)]
            i -= 1
            continue
        for line, reads in plot_dict.items():
            t = 0
            for read in reads:
                if overlaps(v[1], read[1][1]) > 0:
                    t = 1
            if t == 0:
                plot_dict[line].append((k, v))
                break

        if t == 1:
            plot_dict[i] = [(k, v)]
            i -= 1

    return plot_dict


def pdf_report(figs, output):
    merger = PdfFileMerger()
    for fig in figs:
        pdf_file = io.BytesIO()
        pio.write_image(fig, pdf_file, "pdf")
        pdf_file.seek(0)
        merger.append(pdf_file)

    merger.write(output)


def SetColor(x):
    if x == 0:
        return "blue"
        # return 'white'
    if x == 1:
        return "red"
        # return 'black'


def process_bam(
    bam, chrom, start, end, tag_name=None, tag_value=None, min_prob=0.5, max_prob=0.5
):
    """Process BAM file for modified base calls - now using pysam.

    This function now uses pysam instead of modbampy for better compatibility
    and to avoid deprecated dependencies.

    Args:
        bam: Path to BAM file
        chrom: Chromosome name
        start: Start position
        end: End position
        tag_name: Optional tag for filtering (e.g., "HP" for haplotype)
        tag_value: Required value for tag_name
        min_prob: Minimum probability for canonical call
        max_prob: Minimum probability for modified call

    Returns:
        dict: {read_name: [read_length, (start, end), OrderedDict({pos: call})]}
    """
    return process_bam_pysam(bam, chrom, start, end, tag_name, tag_value, min_prob, max_prob)


def process_bam_strands(
    bam, chrom, start, end, tag_name=None, tag_value=None, min_prob=0.5, max_prob=0.5
):
    """Process BAM file and separate by read strand - now using pysam.

    This function now uses pysam instead of modbampy for better compatibility
    and to avoid deprecated dependencies.

    Args:
        bam: Path to BAM file
        chrom: Chromosome name
        start: Start position
        end: End position
        tag_name: Optional tag for filtering
        tag_value: Required value for tag_name
        min_prob: Minimum probability for canonical call
        max_prob: Minimum probability for modified call

    Returns:
        tuple: (dict_per_read_mod_neg, dict_per_read_mod_pos)
    """
    return process_bam_strands_pysam(bam, chrom, start, end, tag_name, tag_value, min_prob, max_prob)


def process_bam_pysam(
    bam, chrom, start, end, tag_name=None, tag_value=None, min_prob=0.5, max_prob=0.5
):
    """Process BAM file using pysam for modified base calls.

    Drop-in replacement for process_bam() that uses pysam instead of modbampy.
    This function extracts modification calls and binarizes them based on probability thresholds.

    Args:
        bam: Path to BAM file
        chrom: Chromosome name
        start: Start position (0-based)
        end: End position (0-based)
        tag_name: Optional tag name for filtering (e.g., "HP" for haplotype)
        tag_value: Required value for tag_name
        min_prob: Minimum probability threshold for canonical call (default 0.5)
        max_prob: Minimum probability threshold for modified call (default 0.5)

    Returns:
        dict: {read_name: [read_length, (start, end), OrderedDict({pos: call})]}
              where call is 0 (canonical), 1 (modified), or -1 (ambiguous, not stored)
    """
    dict_per_read_mod = {}

    with pysam.AlignmentFile(bam, 'rb') as bam_file:
        for read in bam_file.fetch(chrom, start, end):
            # Tag filtering (e.g., for haplotype-specific analysis)
            if tag_name is not None:
                try:
                    tag_val = read.get_tag(tag_name)
                    if tag_val != tag_value:
                        continue
                except KeyError:
                    # Read doesn't have this tag, skip it
                    continue

            # Calculate read overlap with requested region
            read_start = max(read.reference_start, start)
            read_end = min(read.reference_end, end)
            read_len = read_end - read_start

            # Build query position -> reference position mapping
            # This handles soft clips, insertions, deletions correctly
            # Returns dict: {qpos: rpos, ...} where rpos can be None for insertions/soft clips
            qpos_to_rpos = dict(read.get_aligned_pairs())

            mapped_modbase = {}

            # Check if read has any modified bases
            if not read.modified_bases:
                # No modifications found, store empty dict for this read
                dict_per_read_mod[read.query_name] = [
                    read_len,
                    (read_start, read_end),
                    collections.OrderedDict()
                ]
                continue

            # Process all modification types (e.g., 5mC='m', 5hmC='h')
            # modified_bases structure: {(canonical_base, strand, mod_code): [(qpos, qual), ...]}
            for (cbase, mod_strand, mbase), positions in read.modified_bases.items():
                for qpos, score in positions:
                    # Map query position to reference position
                    rpos = qpos_to_rpos.get(qpos)

                    # Skip if position is not aligned to reference (soft clip, insertion)
                    if rpos is None:
                        continue

                    # Apply strand-specific offset (matching modbampy behavior)
                    # modbampy uses rpos-1 for reverse strand reads
                    if read.is_reverse:
                        rpos = rpos - 1

                    # Skip invalid positions (equivalent to modbampy's rpos == -1 check)
                    if rpos < 0:
                        continue

                    # Binarize the modification call based on quality score (0-255)
                    call = binerize_mod_call(score, min_prob, max_prob)

                    # Only store valid calls (0 or 1, not -1 for ambiguous)
                    if call != -1:
                        # If multiple modifications at same position, last one wins
                        # (This matches modbampy behavior where dict assignment overwrites)
                        mapped_modbase[rpos] = call

            # Store result in same format as modbampy version
            dict_per_read_mod[read.query_name] = [
                read_len,
                (read_start, read_end),
                collections.OrderedDict(sorted(mapped_modbase.items()))
            ]

    return dict_per_read_mod


def process_bam_strands_pysam(
    bam, chrom, start, end, tag_name=None, tag_value=None, min_prob=0.5, max_prob=0.5
):
    """Process BAM file and separate by read strand using pysam.

    Drop-in replacement for process_bam_strands() using pysam.
    Separates reads into forward (+) and reverse (-) strand groups.

    Args:
        bam: Path to BAM file
        chrom: Chromosome name
        start: Start position
        end: End position
        tag_name: Optional tag name for filtering
        tag_value: Required value for tag_name
        min_prob: Minimum probability for canonical call
        max_prob: Minimum probability for modified call

    Returns:
        tuple: (dict_per_read_mod_neg, dict_per_read_mod_pos)
               Two dicts with same structure as process_bam_pysam()
    """
    dict_per_read_mod_pos = {}
    dict_per_read_mod_neg = {}

    with pysam.AlignmentFile(bam, 'rb') as bam_file:
        for read in bam_file.fetch(chrom, start, end):
            # Tag filtering
            if tag_name is not None:
                try:
                    tag_val = read.get_tag(tag_name)
                    if tag_val != tag_value:
                        continue
                except KeyError:
                    continue

            # Calculate read overlap
            read_start = max(read.reference_start, start)
            read_end = min(read.reference_end, end)
            read_len = read_end - read_start

            # Determine which dict to use based on read strand
            if read.is_reverse:
                target_dict = dict_per_read_mod_neg
            else:
                target_dict = dict_per_read_mod_pos

            # Build position mapping
            qpos_to_rpos = dict(read.get_aligned_pairs())

            mapped_modbase = {}

            if read.modified_bases:
                # Process all modification types
                for (cbase, mod_strand, mbase), positions in read.modified_bases.items():
                    for qpos, score in positions:
                        rpos = qpos_to_rpos.get(qpos)

                        # NOTE: modbampy returns rpos=-1 for unaligned positions (soft clips)
                        # pysam returns None. Convert None to -1 to match modbampy behavior
                        if rpos is None:
                            rpos = -1

                        # Apply strand-specific offset
                        if read.is_reverse:
                            rpos = rpos - 1

                        # NOTE: Original modbampy process_bam_strands() doesn't filter rpos < 0
                        # This is a bug that allows negative positions (e.g., -2) to be stored
                        # Matching original behavior for exact equivalence during migration
                        # TODO: Fix this bug after migration is complete

                        call = binerize_mod_call(score, min_prob, max_prob)

                        if call != -1:
                            mapped_modbase[rpos] = call

            # Store in appropriate strand dict
            target_dict[read.query_name] = [
                read_len,
                (read_start, read_end),
                collections.OrderedDict(sorted(mapped_modbase.items()))
            ]

    return dict_per_read_mod_neg, dict_per_read_mod_pos


def get_reads(
    bams,
    chrom,
    start,
    end,
    hap=None,
    strand=None,
    samp_names=None,
    min_prob=0.5,
    max_prob=0.5,
):

    dicts = []
    if hap:
        if not samp_names:
            titles = []
            samp_list = ["Sample " + str(i) for i in range(1, len(bams) + 1)]
            for samp in samp_list:
                titles.append(samp + " (haplotype 1)")
                titles.append(samp + " (haplotype 2)")
        if samp_names:
            titles = []
            samp_list = samp_names
            for samp in samp_list:
                titles.append(samp + " (haplotype 1)")
                titles.append(samp + " (haplotype 2)")

        for bam in bams:
            reads_hp1 = process_bam(
                bam,
                chrom,
                start,
                end,
                tag_name="HP",
                tag_value=1,
                min_prob=min_prob,
                max_prob=max_prob,
            )
            reads_hp2 = process_bam(
                bam,
                chrom,
                start,
                end,
                tag_name="HP",
                tag_value=2,
                min_prob=min_prob,
                max_prob=max_prob,
            )
            dicts.append(reads_hp1)
            dicts.append(reads_hp2)

    elif strand:
        if not samp_names:
            titles = []
            samp_list = ["Sample " + str(i) for i in range(1, len(bams) + 1)]
            for samp in samp_list:
                titles.append(samp + " (strand -)")
                titles.append(samp + " (strand +)")
        if samp_names:
            titles = []
            samp_list = samp_names
            for samp in samp_list:
                titles.append(samp + " (strand -)")
                titles.append(samp + " (strand +)")

        for bam in bams:
            reads_neg, reads_pos = process_bam_strands(
                bam, chrom, start, end, min_prob=min_prob, max_prob=max_prob
            )
            dicts.append(reads_neg)
            dicts.append(reads_pos)

    else:

        if not samp_names:
            titles = ["Sample " + str(i) for i in range(1, len(bams) + 1)]
        if samp_names:
            titles = samp_names
        for bam in bams:
            reads = process_bam(
                bam, chrom, start, end, min_prob=min_prob, max_prob=max_prob
            )
            dicts.append(reads)
    return dicts, titles
