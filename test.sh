#!/bin/sh
set -e

./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestTransRKt
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestComplExKt
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestDistMultKt
./gradlew execute -PmainClass=jp.live.ugai.tugraph.Test6Kt
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestQuatEKt
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestRotatEKt
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestMatryoshkaKt
./gradlew execute -PmainClass=jp.live.ugai.tugraph.TestMatryoshkaRotatEKt
