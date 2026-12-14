"""Retrain from the raw corpus and reproduce every result:  python run_all.py"""
import time

from tasks import (task1_preprocess, task2_estimate, task3_viterbi_demo, task4_tagger_demo,
                   task5_evaluate, task6_gpac, task7_errors)

TASKS = [task1_preprocess, task2_estimate, task3_viterbi_demo, task4_tagger_demo,
         task5_evaluate, task6_gpac, task7_errors]


def main():
    start = time.time()
    for task in TASKS:
        task.main()
    print(f"\nFinished in {time.time() - start:.0f} seconds. See the 'outputs' folder.")


if __name__ == "__main__":
    main()
