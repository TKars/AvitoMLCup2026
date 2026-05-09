BASE=https://storage.yandexcloud.net/datafest2026/datafest_2026_v2_v4
# curl -O $BASE/item_features.parquet
# curl -O $BASE/contact_eids.csv
# curl -O $BASE/eval_users.csv
# curl -O $BASE/eval_user_events.zip
# curl -O $BASE/prepare_local_eval.py
# curl -O $BASE/popular.py
# curl -O $BASE/submission_popular.csv     # готовый сабмит popular (можно сразу залить как sanity-check)
# for i in 000-019 020-039 040-059 060-079 080-099; do
#     curl -O $BASE/train_${i}.zip
# done

for i in 000-019 020-039 040-059 060-079 080-099; do
    unzip train_${i}.zip
done