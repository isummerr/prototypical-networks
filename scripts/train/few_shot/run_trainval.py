import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from trainval import main

parser = argparse.ArgumentParser(description='Re-run prototypical networks training in trainval mode')

parser.add_argument('--model.model_path', type=str, default='results/best_model.pt', metavar='MODELPATH',
                    help="location of pretrained model to retrain in trainval mode")

args = vars(parser.parse_args())

main(args)
