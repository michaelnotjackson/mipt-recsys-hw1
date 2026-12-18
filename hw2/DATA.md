# ДЗ-2. Данные Дзена

Шейко Михаил Андреевич

Из каталога `hw2` скачайте и распакуйте [архив Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0).

```bash
mkdir -p data
curl -fL 'https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1' \
  | tar -xzf - -C data zen_dataset/user_ratings.gz zen_dataset/item_meta.gz
```
