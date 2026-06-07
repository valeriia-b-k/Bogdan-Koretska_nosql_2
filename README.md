# Завдання 2. Семантичний пошук за науковими статтями

## Опис проєкту

У цьому проєкті реалізовано пайплайн семантичного пошуку за анотаціями наукових статей з arXiv.  
Користувач вводить запит природною мовою, а система знаходить релевантні статті не лише за збігом слів, а й за змістом.

Проєкт складається з таких етапів:

1. Підготовка підмножини arXiv Dataset.
2. Генерація ембеддингів за допомогою `allenai/specter2_base`.
3. Завантаження векторів і метаданих у Pinecone.
4. Семантичний пошук і пошук із фільтрацією.
5. Порівняння стратегій chunking.
6. Гібридний пошук BM25 + векторний пошук через RRF.
7. Аналіз результатів і висновки.

## Структура проєкту

```text
.
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── data/
│   └── arxiv_subset.parquet
├── embeddings/
│   └── embeddings.npy
└── scripts/
    ├── 01_prepare_data.py
    ├── 02_embed.py
    ├── 03_load_to_pinecone.py
    ├── 04_search.py
    ├── 05_chunking.py
    └── 06_hybrid_search.py
```

Оскільки `.env` містить секретні дані, він доданий у `.gitignore`. Також у `.gitignore` додано папки `data/` та `embeddings/`, бо вони містять великі або згенеровані файли, які не потрібно зберігати в Git.

## Частина 1. Підготовка даних

На першому етапі було підготовлено підмножину arXiv Dataset. Початковий файл `arxiv-metadata-oai-snapshot.json` має формат JSONL, тобто кожен рядок є окремим JSON-об’єктом з інформацією про одну наукову статтю.

Скрипт `scripts/01_prepare_data.py` виконує такі дії:

1. читає файл `arxiv-metadata-oai-snapshot.json`;
2. відбирає записи, у яких є заголовок і анотація;
3. очищує переноси рядків у полях `title` та `abstract`;
4. виділяє основну категорію статті;
5. визначає рік публікації за першою версією статті;
6. форматує список авторів;
7. зберігає результат у файл `data/arxiv_subset.parquet`.

Щоб датасет був корисним для подальших фільтрів за роком, було взято не просто перші 10 000 записів, а змішану підмножину:

- 3 000 старих статей;
- 7 000 новіших статей.

Це потрібно, тому що оригінальний JSONL-файл arXiv іде майже хронологічно. Якщо взяти перші 10 000 записів, усі вони будуть лише за 2007 рік, і фільтр “останні роки” у наступних частинах не матиме сенсу.

Запуск скрипта:

```powershell
python scripts/01_prepare_data.py
```

Результат виконання:

```text
Reading arXiv dataset: 1076848it [00:22, 48664.14it/s]

Loaded papers: 10000
Old papers: 3000
Recent papers: 7000

Top-10 categories:
category
astro-ph             600
hep-ph               408
quant-ph             380
cs.CV                363
hep-th               317
cond-mat.mtrl-sci    301
gr-qc                267
cond-mat.mes-hall    262
cs.IT                260
math.AP              256
Name: count, dtype: int64

Year distribution:
year
2007    3000
2019    7000
Name: count, dtype: int64

Example record:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and   LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is presented for the production of massive photon pairs at hadron colliders. All next-to-leading order perturbative contributions from quark-antiquark, gluon-(anti)quark, and gluon-gluon subprocesses are included, as well as all-orders resummation of initial-state gluon radiation valid at next-to-next-to-leading logarithmic accuracy. The region of phase space is specified in which the calculation is most reliable. Good agreement is demonstrated with data from the Fermilab Tevatron, and predictions are made for more detailed tests with CDF and DO data. Predictions are shown for distributions of diphoton pairs produced at the energy of the Large Hadron Collider (LHC). Distributions of the diphoton pairs from the decay of a Higgs boson are contrasted with those produced from QCD processes at the LHC, showing that enhanced sensitivity to the signal can be obtained with judicious selection of events.', 'authors': 'Balázs C., Berger E. L., Nadolsky P. M., Yuan C. -P.', 'year': 2007, 'category': 'hep-ph'}

Saved to: data/arxiv_subset.parquet
```

Таким чином, JSONL-датасет перетворено на компактний parquet-файл, який буде використовуватися на наступних кроках для генерації ембеддингів, завантаження у Pinecone та пошуку.   

## 1.2. Вибір інструментів

У цьому завданні для реалізації семантичного пошуку використовується Pinecone як векторна база даних і `allenai/specter2_base` як модель для побудови ембеддингів наукових статей.

### Порівняння Pinecone, Qdrant і Chroma

Pinecone — це керована хмарна векторна база даних. Її головна перевага в тому, що вона майже повністю знімає з розробника інфраструктурну роботу: не потрібно самостійно розгортати сервери, налаштовувати кластер, моніторити низькорівневі параметри індексу або вручну думати про масштабування. Для навчального проєкту це зручно, бо можна зосередитися саме на пайплайні семантичного пошуку: підготувати дані, створити ембеддинги, завантажити їх в індекс і виконати пошукові запити. Недолік Pinecone — це vendor lock-in: дані й індекси зберігаються у зовнішньому сервісі, а міграція на іншу систему може потребувати додаткової роботи. Я б обрала Pinecone для MVP, навчального проєкту або продакшн-системи, де важлива швидкість запуску і немає бажання підтримувати власну інфраструктуру.

Qdrant — це open-source векторна база даних, написана на Rust. Вона може запускатися локально або на власному сервері через Docker/Kubernetes, а також має managed cloud-варіант. На відміну від Pinecone, Qdrant дає більше контролю над інфраструктурою, конфігурацією та зберіганням даних. Це важливо, якщо дані не можна передавати у зовнішній хмарний сервіс через вимоги безпеки або compliance. Qdrant також добре підходить для сценаріїв, де потрібна ефективна фільтрація за метаданими та висока продуктивність при великих навантаженнях. Я б обрала Qdrant для production-системи, де команда готова самостійно підтримувати інфраструктуру і хоче мати повний контроль над даними.

Chroma — це простіша векторна база даних, яка добре підходить для локальних експериментів, прототипів і RAG-пайплайнів. Її можна запускати локально без складної інфраструктури, тому вона зручна для швидкої перевірки ідей. У порівнянні з Pinecone і Qdrant, Chroma простіша у старті, але менш орієнтована на великі production-навантаження. Я б обрала Chroma для невеликого локального застосунку, навчального експерименту або прототипу, коли важливо швидко перевірити логіку векторного пошуку без налаштування окремого сервера чи хмарного сервісу.

Отже, вибір залежить від сценарію. Pinecone найзручніший, коли потрібен швидкий старт і мінімум DevOps. Qdrant краще підходить, коли потрібні контроль, self-hosted розгортання і продуктивність. Chroma — хороший варіант для локальних експериментів і простих прототипів.

### Чому обрана модель `specter2_base`, а не `all-MiniLM-L6-v2`

Для цього завдання обрана модель `allenai/specter2_base`, тому що корпус складається з наукових статей arXiv, тобто текстів зі специфічною структурою: заголовок, анотація, автори, категорії, наукова термінологія. Універсальна модель `all-MiniLM-L6-v2` добре підходить для загального семантичного пошуку по реченнях і коротких абзацах, але вона не спеціалізована саме на наукових документах. Вона може добре вловлювати загальну близькість фраз, але не обов’язково оптимально розуміє зв’язки між науковими темами, цитуваннями, напрямами досліджень і термінологією.

У картці моделі `allenai/specter2_base` зазначено, що SPECTER2 є наступником SPECTER і може генерувати task-specific embeddings для наукових задач. Також там сказано, що за комбінацією заголовка й анотації наукової статті або короткого текстового запиту модель може створювати ефективні ембеддинги для подальших застосувань. Це добре відповідає нашому завданню, бо ми саме об’єднуємо `title` і `abstract` у форматі `title + " [SEP] " + abstract`, а потім використовуємо отримані вектори для пошуку схожих наукових статей.

Додатково в картці моделі описано, що SPECTER2 навчалася на великій кількості citation triplets наукових статей, а також на задачах SciRepEval. Серед форматів задач вказані Classification, Regression, Proximity / Retrieval та Adhoc Search. Для нашого проєкту найважливішими є саме Proximity / Retrieval і Adhoc Search, тому що ми будуємо систему, де користувач вводить текстовий запит, а система має знайти найближчі за змістом наукові документи.

Тому `specter2_base` краще підходить для цього завдання, ніж універсальна `all-MiniLM-L6-v2`: вона ближча до предметної області, навчалася на наукових текстах і citation links, а її призначення безпосередньо пов’язане з пошуком та представленням наукових документів.

### Рекомендована метрика схожості

У картці `allenai/specter2_base` явно описано використання моделі для побудови ембеддингів наукових статей і пошукових задач, але не вказано окрему жорстку вимогу на кшталт “використовуйте тільки cosine similarity” або “використовуйте тільки dot product”. Тому при створенні індексу важливо самостійно узгодити метрику з тим, як ми готуємо ембеддинги.

У цьому проєкті ембеддинги нормалізуються під час генерації:

```python
normalize_embeddings=True
```

Це означає, що кожен вектор має довжину приблизно 1. Для таких векторів cosine similarity і dot product стають еквівалентними за ранжуванням: якщо два вектори нормалізовані, їхній скалярний добуток дорівнює косинусній схожості. Тому для індексу можна використовувати метрику `cosine`, яка є природною для семантичного пошуку текстів і добре інтерпретується як близькість за напрямком у векторному просторі.

Це важливо при створенні індексу, бо метрика визначає саме поняття “схожості” у векторній базі. Якщо вибрати невідповідну метрику, база може ранжувати результати не так, як очікується: найближчими будуть не ті документи, які справді найближчі за змістом. Наприклад, для ненормалізованих векторів dot product враховує не лише напрямок, а й довжину вектора, тому довші вектори можуть отримувати більший score навіть не через кращу семантичну відповідність. У нашому випадку нормалізація робить результати стабільнішими, а використання cosine similarity в Pinecone є логічним вибором для семантичного пошуку за науковими текстами.

## 1.3. Отримання ембеддингів

На цьому етапі тексти наукових статей перетворюються у векторні представлення — ембеддинги. Для кожної статті використовується поєднання заголовка та анотації у форматі:

```python
title + " [SEP] " + abstract
```

Токен `[SEP]` використовується як розділювач між заголовком і анотацією. Це важливо, тому що модель `allenai/specter2_base` працює з науковими текстами, де заголовок і анотація разом описують зміст статті. 

Для генерації ембеддингів використовується скрипт:

```powershell
python scripts/02_embed.py
```

Скрипт виконує такі дії:

1. завантажує підготовлений датасет з файлу `data/arxiv_subset.parquet`;
2. формує текст для кожної статті у форматі `title + " [SEP] " + abstract`;
3. завантажує модель `allenai/specter2_base`;
4. кодує всі тексти батчами;
5. нормалізує ембеддинги;
6. зберігає результат у файл `embeddings/embeddings.npy`.

Під час кодування використовується параметр:

```python
normalize_embeddings=True
```

Це означає, що кожен отриманий вектор нормалізується до одиничної довжини, тобто його норма приблизно дорівнює 1.

### Чому cosine similarity еквівалентна dot product для нормалізованих ембеддингів

Косинусна схожість між двома векторами `a` і `b` визначається як скалярний добуток цих векторів, поділений на добуток їхніх довжин:

```text
cosine_similarity(a, b) = (a · b) / (||a|| · ||b||)
```

Тут `a · b` — це скалярний добуток, а `||a||` і `||b||` — довжини, або норми, векторів.

Якщо ембеддинги нормалізовані, то кожен вектор має одиничну довжину:

```text
||a|| = 1
||b|| = 1
```

Тоді формула косинусної схожості спрощується:

```text
cosine_similarity(a, b) = (a · b) / (1 · 1)
```

Тобто:

```text
cosine_similarity(a, b) = a · b
```

Саме тому для нормалізованих ембеддингів cosine similarity і dot product дають однакове числове значення і однаковий порядок ранжування результатів. Якщо один документ має більший dot product із запитом, він одночасно має й більшу cosine similarity із цим запитом.

Це важливо для векторного пошуку, бо метрика визначає, які документи система вважатиме найближчими. Якщо вектори нормалізовані, можна використовувати як cosine similarity, так і dot product без зміни логіки ранжування. У цьому проєкті використовується нормалізація ембеддингів, тому результати пошуку за cosine similarity будуть узгоджені з результатами за dot product.

На практиці це також пояснює, чому перед збереженням ембеддингів ми перевіряємо норму першого вектора. Якщо вона близька до `1.0`, значить нормалізація спрацювала коректно.

### Результат виконання скрипта

Скрипт `scripts/02_embed.py` було запущено командою:

```powershell
python scripts/02_embed.py
```

Щоб уникнути втрати прогресу при перериванні процесу, скрипт було реалізовано з проміжним збереженням результатів у файл embeddings/embeddings_partial.npy. Після кожного батчу скрипт зберігав checkpoint і міг продовжити роботу з останнього збереженого місця.

Фінальний результат виконання:

Saved checkpoint: 10000/10000 (100.00%)

Embedding statistics:
Texts encoded: 10000
Embeddings shape: (10000, 768)
Embedding dimension: 768
Norm of first embedding: 1.0000

Saved final embeddings to: embeddings/embeddings.npy

Розмірність ембеддингів дорівнює 768, що відповідає очікуваній розмірності моделі allenai/specter2_base. Норма першого ембеддингу дорівнює 1.0000, тобто нормалізація спрацювала коректно. Це важливо для подальшого пошуку, тому що нормалізовані вектори дозволяють коректно порівнювати cosine similarity і dot product.

## Частина 2. Завантаження даних і метаданих у Pinecone

На цьому етапі підготовлені ембеддинги були завантажені у векторну базу даних Pinecone. Для цього використовується скрипт:

```powershell
python scripts/03_load_to_pinecone.py

Індекс створено з такими параметрами:
Index name: arxiv-papers
Vector dimension: 768
Metric: cosine
Cloud: aws
Region: us-east-1

Метадані для кожного вектора містять:
arxiv_id
title
abstract
authors
year
category
```

Поле abstract обрізається до 500 символів, а authors — до 200 символів. Це зроблено для того, щоб метадані не ставали занадто великими. У Pinecone метадані зберігаються разом із вектором і використовуються для фільтрації та швидкого відображення результатів пошуку. Повний текст анотації при потребі можна брати з локального parquet-файлу за arxiv_id.

Під час першого запуску зєднання з Pinecone перервалося на частині батчів, тому скрипт було доопрацьовано: додано повторні спроби (retry) і файл прогресу embeddings/pinecone_upload_progress.json. Завдяки цьому при повторному запуску скрипт може продовжити завантаження з останнього успішно збереженого батчу, а не починати все спочатку.

Фінальний результат:
Total vectors in index: 10000

## Частина 3. Пошукові запити

На цьому етапі було реалізовано скрипт `scripts/04_search.py`, який виконує семантичний пошук по індексу Pinecone і порівнює різні метрики схожості на локальних ембеддингах.

На початку скрипт завантажив модель, локальний parquet-файл і масив ембеддингів:

```text
Dataset rows: 10000
Embeddings shape: (10000, 768)
```

### Чистий семантичний пошук

Перші результати:

```text
#1
Title: Encoding Candlesticks as Images for Patterns Classification Using Convolutional Neural Networks
Category: cs.CE
Year: 2019
Score: 0.8423

#2
Title: A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels
Category: cs.CV
Year: 2019
Score: 0.8393

#3
Title: Machine Teaching in Hierarchical Genetic Reinforcement Learning: Curriculum Design of Reward Functions for Swarm Shepherding
Category: cs.AI
Year: 2019
Score: 0.8366
```

Цей приклад показує, що семантичний пошук не шукає лише точні збіги слів. Запит сформульований як “навчання машин розпізнавати об’єкти на зображеннях”, а в результатах з’являються статті про image classification, convolutional neural networks, computer vision та machine teaching. Тобто система шукає документи за змістом, а не лише за однаковими токенами.

### Пошук із фільтрацією

Для пошуку з фільтрацією було використано запит:

```text
reinforcement learning
```

Фільтр:

```python
{
    "$and": [
        {"category": {"$eq": "cs.LG"}},
        {"year": {"$gte": 2019}},
    ]
}
```

Результати:

```text
#1
Title: Amplifying the Imitation Effect for Reinforcement Learning of UCAV's Mission Execution
Category: cs.LG
Year: 2019
Score: 0.8648

#2
Title: Optimal Decision-Making in Mixed-Agent Partially Observable Stochastic Environments via Reinforcement Learning
Category: cs.LG
Year: 2019
Score: 0.8623

#3
Title: Representation Learning on Graphs: A Reinforcement Learning Application
Category: cs.LG
Year: 2019
Score: 0.8613
```

У цьому випадку Pinecone повернув лише документи, які одночасно відповідають семантичному запиту і мають потрібні метадані: категорію `cs.LG` та рік `2019` або новіший. Це важливо, бо в реальних пошукових системах часто потрібно не просто знайти схожий текст, а ще й обмежити результати за роком, категорією, мовою, автором або іншими атрибутами.

У завданні як приклад згадується фільтр “за останні 5 років”. У моїй підмножині arXiv є статті за 2007 і 2019 роки, тому для демонстрації фільтрації було використано умову `year >= 2019`. Принцип залишається тим самим: пошук обмежується певним часовим діапазоном і категорією.

### Пошук старіших статей

Для порівняння було виконано пошук старіших статей за запитом:

```text
quantum field theory
```

Фільтр:

```python
{
    "year": {"$lt": 2015}
}
```

Результати:

```text
#1
Title: Discrete and Continuum Quantum Gravity
Category: hep-th
Year: 2007
Score: 0.8776

#2
Title: Nuclear forces from chiral effective field theory
Category: nucl-th
Year: 2007
Score: 0.8697

#3
Title: Conformal Field Theory and Operator Algebras
Category: math-ph
Year: 2007
Score: 0.8621
```

Цей пошук показує, що фільтр за роком справді змінює видачу: система шукає не по всьому корпусу, а тільки серед старіших документів. У результатах з’являються статті, які відповідають запиту і належать до старої частини датасету.

### Порівняння метрик схожості

Для локального порівняння метрик було використано запит:

```text
machine learning for image recognition
```

Порівнювалися три підходи:

1. `cosine similarity`;
2. `dot product`;
3. `L2 distance`.

Результати для `cosine similarity`:

```text
#1
paper_5457
Score: 0.8697
Title: Image Recognition of Tea Leaf Diseases Based on Convolutional Neural Network

#2
paper_8040
Score: 0.8673
Title: Optimization Problems for Machine Learning: A Survey

#3
paper_7025
Score: 0.8620
Title: RNNSecureNet: Recurrent neural networks for Cyber security use-cases

#4
paper_5217
Score: 0.8615
Title: Face Recognition System

#5
paper_7092
Score: 0.8570
Title: Iterative Deep Learning Based Unbiased Stereology With Human-in-the-Loop
```

Результати для `dot product` повністю збіглися з `cosine similarity`:

```text
#1 paper_5457
#2 paper_8040
#3 paper_7025
#4 paper_5217
#5 paper_7092
```

Результати для `L2 distance` також дали той самий порядок топ-5:

```text
#1 paper_5457
#2 paper_8040
#3 paper_7025
#4 paper_5217
#5 paper_7092
```

Відмінність лише в тому, що для `cosine similarity` і `dot product` більше значення означає більшу схожість, а для `L2 distance` навпаки: менша відстань означає більшу близькість.

### Чи збігаються топ-5 для cosine і dot product і чому?

Так, у цьому експерименті топ-5 для `cosine similarity` і `dot product` повністю збігаються. Це очікуваний результат, бо ембеддинги були згенеровані з параметром `normalize_embeddings=True`. Отже, кожен вектор має одиничну довжину.

Тобто для нормалізованих векторів cosine similarity чисельно дорівнює dot product. Саме тому обидві метрики повернули однаковий порядок документів.

### Чи відрізняються результати для L2 і чому?

У цьому експерименті результати для `L2 distance` не відрізняються за порядком від `cosine similarity` і `dot product`. Причина також у нормалізації векторів. Для одиничних векторів існує зв’язок між евклідовою відстанню і косинусною схожістю:

Це означає, що якщо cosine similarity зростає, то L2 distance зменшується. Тому максимальна cosine similarity відповідає мінімальній L2 distance. В результаті порядок документів може збігатися, хоча самі score мають інший зміст: cosine і dot потрібно максимізувати, а L2 — мінімізувати.

### Що сталося б, якби ембеддинги не були нормалізовані?

Якби ембеддинги не були нормалізовані, результати для `cosine similarity`, `dot product` і `L2 distance` могли б відрізнятися. Cosine similarity враховує переважно напрямок векторів, тобто семантичну близькість. Dot product враховує і напрямок, і довжину вектора, тому документи з більшою нормою могли б отримувати вищий score навіть не через кращу змістову відповідність. L2 distance також чутлива до абсолютної довжини векторів, тому ненормалізовані вектори могли б змінити порядок результатів.

Саме тому нормалізація ембеддингів важлива для стабільного семантичного пошуку: вона прибирає вплив довжини вектора і дозволяє порівнювати документи переважно за напрямком у векторному просторі, тобто за змістовною близькістю.

## Частина 4. Chunking

На цьому етапі було реалізовано розбиття довгих текстів на фрагменти — chunks. Chunking дозволяє шукати не тільки по всьому документу, а й по окремих змістових фрагментах.

Для цього було використано скрипт:

```powershell
python scripts/05_chunking.py
```

Скрипт виконує такі дії:

1. завантажує підготовлений датасет `data/arxiv_subset.parquet`;
2. вибирає 30 статей із найдовшими анотаціями;
3. розбиває їх двома способами: fixed-size chunking і semantic chunking;
4. створює два окремі Pinecone-індекси;
5. кодує chunks моделлю `allenai/specter2_base`;
6. завантажує chunks у Pinecone;
7. виконує тестові пошукові запити по обох індексах.

### Вибір документів

Для chunking було відібрано 30 статей із найдовшими abstract. Статистика довжини анотацій:

```text
count     30.000000
mean     314.366667
std       30.062559
min      302.000000
25%      304.000000
50%      306.000000
75%      314.000000
max      469.000000
```

Це означає, що для chunking були взяті не випадкові короткі тексти, а саме ті статті, де розбиття на частини має сенс.

### Fixed-size chunking

Перший підхід — fixed-size chunking. У ньому текст розбивається на фрагменти фіксованої довжини за кількістю слів. У цьому проєкті використано:

```text
chunk_size = 80 слів
overlap = 20 слів
```

У результаті fixed-size chunking створив:

```text
Fixed chunks count: 170
```

Перевага цього підходу — простота. Його легко реалізувати, він передбачуваний і добре працює як базовий варіант. Недолік — він не враховує структуру тексту. Fixed-size chunking може розрізати речення або логічну думку посередині.

### Semantic chunking

Другий підхід — semantic chunking. У цьому проєкті він реалізований як розбиття за реченнями: текст спочатку ділиться на речення, а потім речення групуються у chunks до певної максимальної кількості слів.

Було використано:

```text
semantic max words = 100
```

На відміну від fixed-size chunking, semantic chunking не ріже текст просто кожні N слів. Він намагається зберегти цілі речення, тому chunks виглядають більш природно і краще зберігають завершені думки.

У результаті semantic chunking створив:

```text
Semantic chunks count: 126
```

Semantic chunks вийшло менше, ніж fixed chunks, тому що вони довші і складаються з повніших фрагментів тексту.

### Індекси Pinecone

Для двох стратегій chunking було використано два окремі індекси Pinecone:

```text
arxiv-chunks-fixed
arxiv-chunks-semantic
```

Після завантаження Pinecone показав таку статистику:

```text
arxiv-chunks-fixed:
total_vector_count = 170

arxiv-chunks-semantic:
total_vector_count = 126
```

Кожен chunk був збережений як окремий вектор із метаданими:

```text
arxiv_id
title
chunk_text
chunk_number
year
category
```

### Порівняння результатів пошуку

Для перевірки було використано три запити:

```text
neural network image classification
quantum field theory and gravity
reinforcement learning decision making
```

Для запиту:

```text
neural network image classification
```

fixed-size index повернув як перший результат chunk зі статті:

```text
Anomaly Detection in Networks with Application to Financial Transaction Networks
Score: 0.8122
```

semantic index також повернув на першому місці chunk з цієї ж статті:

```text
Anomaly Detection in Networks with Application to Financial Transaction Networks
Score: 0.8075
```

На перший погляд це не ідеальний результат для запиту про image classification. Але це пояснюється тим, що chunk-пошук виконувався не по всьому корпусу, а тільки по 30 найдовших abstract.

Для запиту:

```text
quantum field theory and gravity
```

fixed-size index повернув фрагменти про magnetic field lines, starless cores і astrophysics. Semantic index також повернув близькі за фізичною тематикою результати, зокрема:

```text
Coiling and Squeezing: Properties of the Local Transverse Deviations of Magnetic Field Lines
The Evolution of Dark Matter Halo Properties in Clusters, Filaments, Sheets and Voids
```

Тут видно, що результати частково близькі за науковою областю, але не точно відповідають quantum field theory. Причина така сама: chunk-індекси містять тільки 30 довгих статей, а не весь arXiv subset.

Для запиту:

```text
reinforcement learning decision making
```

обидва індекси знову повернули фрагменти зі статті про anomaly detection. Це пов’язано з тим, що в тексті є слова і смисли, близькі до classification, decision, але в обраних 30 найдовших статтях не було достатньо релевантної статті саме про reinforcement learning.

### Fixed-size vs semantic chunking

Fixed-size chunking створив більше фрагментів — 170 chunks. Це дає більш дрібне покриття тексту, але частина chunks може починатися або закінчуватися посередині думки. 

Semantic chunking створив менше фрагментів — 126 chunks. Його chunks зазвичай краще читаються, бо складаються з цілих речень. Це робить результати зрозумілішими для користувача: знайдений фрагмент частіше виглядає як завершена думка.

У цьому експерименті обидва підходи часто повертали схожі статті, але semantic chunking давав більш природні фрагменти тексту. Fixed-size chunking простіший і дає більше шансів покрити дрібні частини документа, але semantic chunking краще зберігає змістові межі.

Результати пошуку не завжди були ідеально релевантними, тому що індекси chunking містили лише 30 найдовших статей. Для кращої якості в реальній системі chunking варто застосовувати до більшої кількості документів.

### Теоретичні запитання

**Яка стратегія дає більш осмислені чанки?**

Більш осмислені чанки дає semantic chunking. У цьому підході текст спочатку розбивається на речення, а потім речення групуються у фрагменти приблизно однакового розміру. Тому кожен chunk частіше містить завершену думку або логічно пов’язаний набір речень. Це зручно не тільки для embedding-моделі, а й для людини, яка потім читає результат пошуку: знайдений фрагмент виглядає природніше і зрозуміліше.

Fixed-size chunking простіший, але менш “розумний”. Він просто рахує слова і розрізає текст через задану кількість слів, не враховуючи межі речень. Через це chunk може починатися або закінчуватися посередині речення. Такий підхід теж корисний як базовий, але він гірше зберігає структуру тексту. У моєму експерименті semantic chunking створив менше фрагментів, ніж fixed-size chunking, але ці фрагменти були більш читабельними і краще зберігали змістові межі.

**Чи є випадки розрізаних речень і як це впливає на ембеддинги?**

Так, при fixed-size chunking можуть бути випадки розрізаних речень. Це відбувається тому, що текст ділиться за кількістю слів, а не за граматичними або змістовими межами. Наприклад, один chunk може закінчитися в середині пояснення, а наступний початися з продовження тієї ж думки. Через це частина контексту може втрачатися або ставати менш зрозумілою для embedding-моделі.

Для ембеддингів це важливо, бо модель перетворює кожен chunk на один вектор. Якщо chunk містить неповне речення або уривок без початку чи кінця, його embedding може гірше відображати реальний зміст фрагмента. Модель усе одно побудує вектор, але цей вектор може бути менш точним, бо текстовий фрагмент містить неповну думку. Overlap частково вирішує цю проблему, бо частина слів дублюється між сусідніми chunks і контекст не втрачається повністю.

У semantic chunking така проблема значно менша, бо розбиття виконується по реченнях. Chunk зазвичай складається з цілих речень, тому embedding краще представляє завершений змістовий фрагмент.

**Як розмір overlap впливає на кількість чанків і покриття тексту?**

Overlap — це кількість слів, які повторюються між сусідніми chunks при fixed-size chunking. Наприклад, якщо `chunk_size = 80`, а `overlap = 20`, то наступний chunk починається не після 80-го слова, а раніше — із повторенням останніх 20 слів попереднього chunk. Це допомагає зберегти контекст на межах фрагментів.

Чим більший overlap, тим краще покриття тексту на межах chunks. Якщо важлива думка потрапила на кінець одного фрагмента, вона частково повториться в наступному, і модель матиме більше шансів правильно закодувати її зміст. Це особливо корисно, коли текст розбивається механічно і є ризик розрізати речення або пояснення.

Але більший overlap має і недолік: він збільшує кількість chunks. Наприклад, при однаковому `chunk_size` overlap `20` створить більше chunks, ніж overlap `0`, бо крок між початками сусідніх chunks стає меншим. Більша кількість chunks означає більше ембеддингів, більше векторів у Pinecone і більше витрат на зберігання та пошук. Тому overlap — це компроміс: малий overlap дешевший і створює менше фрагментів, але може втрачати контекст; великий overlap краще зберігає контекст, але збільшує обсяг індексу.


## Частина 5. Hybrid search: BM25 + vector search + RRF

На цьому етапі було реалізовано гібридний пошук, який поєднує класичний лексичний пошук BM25 і семантичний векторний пошук через Pinecone.

Для цього використовується скрипт:

```powershell
python scripts/06_hybrid_search.py
```

Скрипт виконує такі дії:

1. завантажує датасет `data/arxiv_subset.parquet`;
2. будує локальний BM25-індекс за полями `title`, `abstract` і `authors`;
3. підключається до Pinecone-індексу `arxiv-papers`;
4. виконує BM25-пошук;
5. виконує vector search;
6. об’єднує результати через Reciprocal Rank Fusion;
7. порівнює результати для трьох запитів.


### Порівняльна таблиця методів пошуку

| Запит | BM25 | Vector search | Hybrid RRF | Найкращий метод |
|---|---|---|---|---|
| `BERT fine-tuning` | Точний збіг з BERT | Слабше за змістом | Змішаний результат | BM25 |
| `Yann LeCun convolutional networks` | Добре знаходить автора | Добре знаходить CNN-тему | Балансує обидва сигнали | Hybrid / Vector |
| `making computers understand human emotions from text` | Релевантно | Дуже релевантно | Найстабільніше | Hybrid |

Для запиту `BERT fine-tuning` BM25 показав найкращий результат, бо знайшов документи з точним терміном `BERT`. Vector search більше орієнтувався на загальну тему навчання та оптимізації моделей, тому перший результат був менш точним.

Для запиту `Yann LeCun convolutional networks` BM25 добре спрацював за іменем автора `LeCun`, а vector search краще знайшов документи про convolutional neural networks. Hybrid RRF об’єднав обидва сигнали.

Для запиту `making computers understand human emotions from text` усі методи дали релевантні результати, але hybrid search виглядає найстабільніше, бо перший результат збігся і для BM25, і для vector search.


### BM25

BM25 — це лексичний пошук. Він добре працює тоді, коли в запиті є конкретні слова, терміни, назви моделей або імена авторів. У цьому проєкті BM25-індекс будувався не тільки за `title` та `abstract`, а й за `authors`. Це було важливо для запиту `Yann LeCun convolutional networks`, тому що ім’я автора є точним лексичним сигналом.

Наприклад, для запиту:

```text
Yann LeCun convolutional networks
```

BM25 на першому місці повернув статтю:

```text
Model-Predictive Policy Learning with Uncertainty Regularization for Driving in Dense Traffic
Authors: Henaff Mikael, Canziani Alfredo, LeCun Yann
```

Цей результат пояснюється тим, що BM25 знайшов точний збіг за автором `LeCun Yann`. Навіть якщо сама стаття не є найкращим змістовим результатом про convolutional networks, BM25 підняв її високо через точний збіг імені.

Для запиту:

```text
BERT fine-tuning
```

BM25 добре знайшов статті з точним словом `BERT`, наприклад:

```text
Assessing BERT's Syntactic Abilities
Passage Re-ranking with BERT
```

Це показує сильну сторону BM25: він добре працює з точними назвами моделей і термінами.

### Vector search

Vector search шукає не за точним збігом слів, а за змістовою близькістю. Запит кодується моделлю `allenai/specter2_base`, після чого Pinecone шукає найближчі вектори в індексі.

Для запиту:

```text
making computers understand human emotions from text
```

vector search повернув дуже релевантні результати:

```text
Emotion Detection using Data Driven Models
The Importance of Socio-Cultural Differences for Annotating and Detecting the Affective States of Students
Deep Learning for Human Affect Recognition: Insights and New Developments
SEWA DB: A Rich Database for Audio-Visual Emotion and Sentiment Research in the Wild
Sentiment Analysis of Czech Texts: An Algorithmic Survey
```

Тут видно перевагу векторного пошуку: навіть якщо в документах не повторюється точне формулювання запиту, система знаходить близькі за змістом теми — emotion detection, affect recognition, sentiment analysis, human-computer interaction.

Але vector search може бути слабшим для запитів із точними назвами або іменами. Наприклад, для `BERT fine-tuning` він не поставив BERT-статті на перше місце, а повернув інші документи, близькі за загальним змістом оптимізації та навчання моделей.

### Hybrid RRF

Hybrid search об’єднує BM25 і vector search через Reciprocal Rank Fusion. RRF працює не з абсолютними score, а з позиціями документів у ранжованих списках. Для кожного документа обчислюється сума:

```text
RRF score = Σ 1 / (k + rank)
```

де `rank` — позиція документа в окремому списку результатів, а `k` — параметр згладжування. У цьому проєкті основним значенням було `k = 60`.

Перевага RRF у тому, що не потрібно напряму порівнювати BM25-score і cosine-score. Вони мають різну природу і різні масштаби, тому просто додавати їх було б некоректно. RRF обходить цю проблему, бо використовує тільки ранги.

Для запиту:

```text
making computers understand human emotions from text
```

hybrid search дав дуже хороший результат: першим залишився документ `Emotion Detection using Data Driven Models`, який був top-1 і в BM25, і у vector search. Це очікувано: якщо документ високо ранжується обома методами, RRF підсилює його позицію.

Для запиту:

```text
Yann LeCun convolutional networks
```

hybrid search поставив на перше місце:

```text
Handwritten Indic Character Recognition using Capsule Networks
```

Цей результат був першим у vector search і добре відповідає темі convolutional networks. Водночас BM25 підняв документ з автором LeCun, бо мав точний збіг імені. Hybrid RRF у цьому випадку збалансував два типи сигналів: точний збіг за автором і змістову близькість до convolutional networks.

Для запиту:

```text
BERT fine-tuning
```

hybrid search поставив першим документ:

```text
Generative Adversarial Networks for Financial Trading Strategies Fine-Tuning and Combination
```

Це не ідеальний результат з погляду BERT, але він демонструє важливий ефект RRF: якщо документ присутній достатньо високо в обох candidate-list, він може піднятися вище за документи, які дуже сильні тільки в одному методі. У цьому випадку слово `fine-tuning` стало сильним сигналом, а BERT-документи залишилися у top-5.

### Порівняння RRF k=60 і k=1

Для запиту:

```text
BERT fine-tuning
```

було додатково порівняно два значення параметра RRF: `k=60` і `k=1`.

Результат при `k=60`:

```text
1. Generative Adversarial Networks for Financial Trading Strategies Fine-Tuning and Combination
2. Assessing BERT's Syntactic Abilities
3. Efficient Evolutionary Methods for Game Agent Optimisation: Model-Based is Best
4. Passage Re-ranking with BERT
5. Evolutionarily-Curated Curriculum Learning for Deep Reinforcement Learning Agents
```

Результат при `k=1`:

```text
1. Assessing BERT's Syntactic Abilities
2. Efficient Evolutionary Methods for Game Agent Optimisation: Model-Based is Best
3. Passage Re-ranking with BERT
4. Evolutionarily-Curated Curriculum Learning for Deep Reinforcement Learning Agents
5. Generative Adversarial Networks for Financial Trading Strategies Fine-Tuning and Combination
```

При `k=60` різниця між позиціями згладжується. Документ, який з’являється в обох списках, може отримати перевагу навіть якщо він не є top-1 в одному конкретному методі. Тому результат стає більш стабільним і менш залежним від першої позиції одного окремого ranking.

При `k=1` верхні позиції мають значно більшу вагу. Тому документи, які стояли першими в BM25 або vector search, отримують сильніший внесок. У нашому прикладі при `k=1` першим став документ `Assessing BERT's Syntactic Abilities`, який був top-1 для BM25. Це краще відповідає запиту `BERT fine-tuning`, бо точний термін `BERT` отримав більшу вагу.

### Теоретичні запитання

**У яких випадках BM25 кращий за vector search?**

BM25 кращий у випадках, коли запит містить точні терміни, назви моделей, скорочення, імена авторів або специфічні ключові слова. Наприклад, у запиті `BERT fine-tuning` слово `BERT` є дуже важливим, і BM25 добре піднімає документи, де воно явно зустрічається. Так само для запиту `Yann LeCun convolutional networks` BM25 знайшов документ, у якому в авторах є `LeCun Yann`.

**У яких випадках vector search кращий за BM25?**

Vector search кращий для запитів, сформульованих природною мовою, де важливий зміст, а не точні слова. Наприклад, запит `making computers understand human emotions from text` не є просто набором ключових слів, а описує ідею задачі. Векторний пошук зміг знайти документи про emotion detection, affect recognition і sentiment analysis, тобто теми, близькі за змістом до запиту.

**Що дає hybrid search?**

Hybrid search поєднує переваги обох підходів. BM25 додає точність для ключових слів, а vector search додає здатність знаходити документи за змістом. RRF дозволяє об’єднати результати без ручної нормалізації score. Це корисно, бо BM25-score і cosine-score не можна напряму порівнювати: вони мають різні шкали. Hybrid search особливо корисний, коли запит містить і точні терміни, і змістовий опис.

**Чи є в hybrid top-5 документи, яких немає в top-5 окремих методів?**

Так, це можливо, бо RRF об’єднує не тільки top-5, а ширші candidate-lists. У скрипті використовувався `candidate_k = 50`, тобто RRF отримував до 50 результатів від BM25 і до 50 результатів від vector search. Документ може не входити в top-5 жодного окремого методу, але бути, наприклад, на 7-й позиції в BM25 і на 8-й позиції у vector search. У такому випадку сумарний RRF-score може підняти його в hybrid top-5.

**Як параметр k впливає на RRF?**

Параметр `k` у RRF контролює, наскільки сильно враховується різниця між верхніми позиціями. При великому `k`, наприклад `k=60`, різниця між rank 1 і rank 5 згладжується. Результат стає стабільнішим і більше винагороджує документи, які зустрічаються в кількох ranking-списках. При малому `k`, наприклад `k=1`, верхні позиції отримують значно більшу вагу. Тому top-1 документи з BM25 або vector search сильніше впливають на фінальний результат.

## Частина 6. Аналіз і висновки

### 1. Семантичний пошук vs BM25

У цій роботі добре видно різницю між семантичним пошуком і BM25. BM25 краще працює тоді, коли в запиті є точні ключові слова, назви моделей, імена авторів або специфічні терміни. Наприклад, для запиту `BERT fine-tuning` BM25 повернув на перших позиціях статті `Assessing BERT's Syntactic Abilities` і `Passage Re-ranking with BERT`. Це логічно, бо слово `BERT` явно присутнє в назвах і анотаціях цих документів. Векторний пошук для цього самого запиту спрацював слабше: він знайшов документи, пов’язані із загальною ідеєю оптимізації, навчання та fine-tuning, але не обов’язково саме з BERT. Тому для запитів із точними назвами моделей або термінами BM25 часто дає кращий результат.

Ще один приклад, де BM25 має перевагу, — запит `Yann LeCun convolutional networks`. BM25 повернув на першому місці статтю `Model-Predictive Policy Learning with Uncertainty Regularization for Driving in Dense Traffic`, тому що в полі авторів є `LeCun Yann`. Це показує сильну сторону лексичного пошуку: якщо користувач шукає конкретного автора, назву моделі або точний термін, BM25 може знайти документ за буквальним збігом. Векторний пошук у цьому випадку краще знайшов статті, пов’язані з convolutional networks, наприклад `Handwritten Indic Character Recognition using Capsule Networks`, але він не так явно врахував ім’я автора.

Семантичний пошук, навпаки, краще працює для природних, описових і перефразованих запитів. Наприклад, для запиту `making computers understand human emotions from text` векторний пошук повернув релевантні документи про emotion detection, affect recognition і sentiment analysis. Першим результатом була стаття `Emotion Detection using Data Driven Models`, яка добре відповідає змісту запиту. Тут користувач не вводить точну назву задачі, а описує її людською мовою. BM25 теж спрацював добре, бо в корпусі були документи зі словами `emotions` і `text`, але семантичний пошук краще показує здатність знаходити близькі за змістом документи навіть тоді, коли формулювання запиту не збігається буквально з текстом статті.

Загальне правило таке: BM25 варто використовувати для запитів із точними словами, назвами моделей, скороченнями, авторами та термінами. Семантичний пошук варто використовувати для змістових запитів природною мовою, коли користувач описує ідею, але не обов’язково знає точні ключові слова. Найкращий практичний підхід — hybrid search, який об’єднує обидва сигнали: BM25 додає точність за словами, а vector search додає розуміння змісту.

### 2. Вплив розміру чанка

Розмір чанка суттєво впливає на якість пошуку. Якщо chunk занадто маленький, наприклад 10–15 слів, він часто не містить достатнього контексту. Окремий короткий фрагмент може включати лише частину речення або кілька термінів без пояснення. У такому випадку embedding-модель будує вектор не для завершеної думки, а для уривка. Це може погіршити якість пошуку, бо вектор буде менш змістовним. Наприклад, фрагмент із 10 слів може містити слова `we propose a method for classification`, але без уточнення, що саме класифікується, якими даними і в якій науковій області.

Якщо chunk занадто великий, наприклад 500+ слів, виникає інша проблема. Такий фрагмент може містити одразу кілька різних ідей: постановку задачі, опис методу, результати, порівняння з іншими підходами. Embedding для такого великого тексту стає “усередненим” представленням багатьох тем. У результаті пошук може втратити точність: користувач шукає конкретний аспект, але вектор представляє весь великий фрагмент загалом. Це особливо помітно в наукових текстах, де одна анотація може містити і теоретичну мотивацію, і експериментальні результати, і технічні деталі.

У цій роботі fixed-size chunking використовував `chunk_size = 80` слів і `overlap = 20` слів, а semantic chunking групував речення приблизно до 100 слів. Такий розмір є компромісом: chunk достатньо довгий, щоб містити завершений контекст, але не настільки великий, щоб змішувати занадто багато різних тем. У результаті fixed-size chunking створив 170 chunks, а semantic chunking — 126 chunks. Semantic chunks вийшли більш природними для читання, бо вони зберігали межі речень.

Оптимального універсального розміру chunk не існує. Він залежить від задачі, типу документів, моделі ембеддингів і того, як користувачі формулюють запити. Для коротких FAQ або довідкових текстів можуть підходити менші chunks. Для наукових статей, де важливо зберегти контекст методу або результату, краще використовувати середні chunks приблизно 80–150 слів. Для дуже довгих технічних документів можна використовувати більші chunks, але бажано з overlap або semantic splitting, щоб не втрачати зміст на межах фрагментів.

### 3. Невідповідна метрика

У цьому проєкті ембеддинги створювалися з параметром `normalize_embeddings=True`, тобто кожен вектор має одиничну довжину. Для таких векторів cosine similarity, dot product і L2 distance тісно пов’язані між собою. Якщо вектори нормалізовані, то dot product чисельно дорівнює cosine similarity, а L2 distance дає той самий порядок ранжування, але в протилежному напрямку: більша cosine similarity відповідає меншій L2 distance.

Тобто для нормалізованих векторів L2 distance і cosine similarity дають однаковий порядок результатів: якщо cosine similarity більша, то L2 distance менша. Тобто якби ми створили Pinecone-індекс з метрикою `euclidean`, але продовжили використовувати нормалізовані ембеддинги, порядок найближчих сусідів у багатьох випадках був би таким самим або дуже близьким до cosine. Проблема була б не в ранжуванні, а в інтерпретації score: для cosine більше значення означає більшу схожість, а для L2 менше значення означає більшу близькість.

Однак якщо модель повертала б ненормалізовані вектори, тоді вибір `euclidean` замість `cosine` міг би суттєво змінити результати. L2 distance враховує не лише напрямок, а й довжину вектора. У текстових ембеддингах довжина не завжди має потрібну семантичну інтерпретацію, тому для семантичного пошуку частіше використовують cosine similarity або dot product з нормалізованими векторами.

### 4. Обмеження Pinecone Starter

Для навчального експерименту з 10 000 статей Pinecone Starter було достатньо, але вже на цьому масштабі з’явилися практичні обмеження. Під час завантаження векторів з’єднання один раз перервалося, тому скрипт 03_load_to_pinecone.py було доопрацьовано: зменшено batch size, додано retry і збереження прогресу. Це показує, що при роботі з великим обсягом векторів важливо робити завантаження стійким до помилок.

Також на безкоштовному рівні важливі квоти на storage, read units і write units. У цьому проєкті використовувалися кілька індексів: arxiv-papers, arxiv-chunks-fixed і arxiv-chunks-semantic. Якщо б ліміт індексів або ресурсів був перевищений, можна було б замість кількох індексів використати один індекс і розділити дані через namespaces, наприклад fixed і semantic.

Якби датасет містив не 10 000, а 10 мільйонів статей, локальний CPU-підхід уже не підійшов би. Ембеддинги потрібно було б рахувати батчами на GPU або розподілено, а завантаження в Pinecone робити потоково з checkpointing, retry і моніторингом. Також треба було б продумати структуру індексів або namespace за роками, категоріями чи типами документів, щоб полегшити фільтрацію.
