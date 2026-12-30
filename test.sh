#!/bin/sh
set -e

for model in transr complex distmult fast-transe quate rotate quate-matryoshka rotate-matryoshka; do
    ./gradlew execute --args="--model $model --epochs 30"
done
