# Text Report (Part C)

## Cleaning
clean_text lowercases, removes web addresses, mentions, hashtags and order references with regex, removes punctuation and digits, and tokenises. preprocess also removes stop words and applies stemming. I chose stemming because it is simple, fast and groups word forms like refund/refunds well enough for routing; exact dictionary forms are not needed to pick a queue.

Five examples:

| ticket_text                                                                           | clean                                                                             |
|:--------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                   | got paneer instead of chicken wrong item delivered this is urgent                 |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                     | card was charged and the app says payment pending this is urgent                  |
| incomplete order delivered, the raita is absent help.example.com/t/XXXX       | incomplete order delivered the raita is absent                                    |
| order delayed by almost an hour, nobody is updating me, thanks                        | order delayed by almost an hour nobody is updating me thanks                      |

Stemming versus lemmatization examples from this corpus: "waiting" stems to "wait" while a lemmatizer gives "wait"; "delayed" stems to "delay" while a lemmatizer gives "delay"; "items" stems to "item" while a lemmatizer gives "item". Stemming can cut words aggressively, but for routing the shared root is enough signal.

## Bag of Words and TF-IDF
- Vocabulary size: 206
- Bag-of-Words matrix shape: (900, 206), zero cells: 96.08 percent
- TF-IDF matrix shape: (900, 206), zero cells: 96.08 percent

Manual TF-IDF example, ticket index 0: "I was promised a refund but nothing has come back to my account, very disappointed!!!"
Preprocessed terms: ['promis', 'refund', 'noth', 'come', 'back', 'account', 'disappoint']
- Term: refund, count in document: 1, total terms: 7
- TF = 1 / 7 = 0.1429
- Documents containing refund: 129 of 900
- IDF = log(900 / 129) = 1.9426
- TF-IDF = 0.1429 x 1.9426 = 0.2775

Five highest-scoring terms in that ticket under tfidf_manual:

| term       |   tfidf |
|:-----------|--------:|
| noth       |  0.5119 |
| come       |  0.5119 |
| back       |  0.4217 |
| account    |  0.3732 |
| disappoint |  0.3628 |

## Class balance

| category              |   count |
|:----------------------|--------:|
| refund_status         |     150 |
| wrong_or_missing_item |     150 |
| payment_failure       |     150 |
| late_delivery         |     150 |
| app_or_account        |     150 |
| food_quality          |     150 |

## Classifier 1: TF-IDF + logistic regression
80/20 split, random_state=42, stratified. Vectoriser fitted on training tickets only. Macro-F1: 0.9443

| category              |   precision |   recall |     f1 |
|:----------------------|------------:|---------:|-------:|
| app_or_account        |      0.9062 |   0.9667 | 0.9355 |
| food_quality          |      1      |   0.9    | 0.9474 |
| late_delivery         |      0.9667 |   0.9667 | 0.9667 |
| payment_failure       |      0.9375 |   1      | 0.9677 |
| refund_status         |      0.931  |   0.9    | 0.9153 |
| wrong_or_missing_item |      0.9333 |   0.9333 | 0.9333 |

Confusion matrix (rows true, columns predicted):

| true \ predicted      |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               29 |              0 |               0 |                 1 |               0 |                       0 |
| food_quality          |                1 |             27 |               0 |                 0 |               1 |                       1 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 1 |              27 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               1 |                      28 |

Saved to models/ticket_tfidf_v1.pkl.

## Classifier 2: sentence embeddings + PyTorch MLP
Tickets encoded with all-MiniLM-L6-v2, embedding matrix (720, 384) for train and (180, 384) for test (384 columns asserted in code). Network: Linear 384 to 128, ReLU, Dropout 0.3, Linear 128 to 6. CrossEntropyLoss on raw logits with integer labels. Adam optimiser, learning rate 0.001, weight decay 0.0001. Dropout and weight decay are the regularization, used to reduce memorising the small training set. Trained 150 epochs with the five-step loop: clear gradients, forward, loss, backward, update. Test evaluation in eval mode with no gradient updates. Macro-F1: 0.9722. Training accuracy at the end: 0.9778.

Training loss:

|   epoch |   training_loss |
|--------:|----------------:|
|      10 |          1.6914 |
|      20 |          1.5269 |
|      30 |          1.3016 |
|      40 |          1.0475 |
|      50 |          0.7998 |
|      60 |          0.5848 |
|      70 |          0.4411 |
|      80 |          0.3371 |
|      90 |          0.2719 |
|     100 |          0.2222 |
|     110 |          0.1943 |
|     120 |          0.1594 |
|     130 |          0.1397 |
|     140 |          0.1219 |
|     150 |          0.1207 |

| category              |   precision |   recall |     f1 |
|:----------------------|------------:|---------:|-------:|
| app_or_account        |      0.9375 |   1      | 0.9677 |
| food_quality          |      1      |   0.9667 | 0.9831 |
| late_delivery         |      1      |   0.9333 | 0.9655 |
| payment_failure       |      1      |   1      | 1      |
| refund_status         |      0.9333 |   0.9333 | 0.9333 |
| wrong_or_missing_item |      0.9677 |   1      | 0.9836 |

Confusion matrix (rows true, columns predicted):

| true \ predicted      |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               30 |              0 |               0 |                 0 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                1 |              0 |              28 |                 0 |               1 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 0 |              28 |                       1 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |

Saved weights to models/ticket_mlp_v1.pt. The loss falls steadily, which shows the network is learning the training tickets. If training accuracy is much higher than test macro-F1, that gap shows some overfitting to the small synthetic training set.

## Comparison and error analysis
Macro-F1: TF-IDF + logistic regression 0.9443, embeddings + MLP 0.9722.

| category              |   tfidf_f1 |   mlp_f1 |
|:----------------------|-----------:|---------:|
| app_or_account        |     0.9355 |   0.9677 |
| food_quality          |     0.9474 |   0.9831 |
| late_delivery         |     0.9667 |   0.9655 |
| payment_failure       |     0.9677 |   1      |
| refund_status         |     0.9153 |   0.9333 |
| wrong_or_missing_item |     0.9333 |   0.9836 |

Wrong predictions:

| classifier               | ticket                                                                                                                                                       | true          | predicted             | likely_cause                                    |
|:-------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------|:----------------------|:------------------------------------------------|
| Embeddings + PyTorch MLP | My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! help.example.com/t/XXXX                                  | late_delivery | refund_status         | second distracting complaint in the same ticket |
| Embeddings + PyTorch MLP | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status | wrong_or_missing_item | second distracting complaint in the same ticket |
| Embeddings + PyTorch MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account        | second distracting complaint in the same ticket |
| Embeddings + PyTorch MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality  | refund_status         | second distracting complaint in the same ticket |
| Embeddings + PyTorch MLP | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery | app_or_account        | second distracting complaint in the same ticket |

Chosen for routing in Parts E and F: TF-IDF + logistic regression, because it is simple, fast, needs no embedding model at prediction time, and its macro-F1 is competitive on this data. classify_ticket in src/text.py uses this classifier. This choice was made on the test set, as the brief allows for routing, with that limitation noted.
