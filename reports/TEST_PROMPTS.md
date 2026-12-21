# Sample text to test in the app

Try clear examples first, then ambiguous ones and discuss why the model may struggle.

| Expected emotion | Text to enter |
|---|---|
| Joy | I finally got the job I wanted, and I can't stop smiling. |
| Sadness | I miss my old friends and feel lonely tonight. |
| Love | I adore my partner and feel such affection for them. |
| Anger | I am furious that they ignored my request again. |
| Fear | I feel nervous about what might happen tomorrow. |
| Surprise | I was shocked to see my friends waiting at my house. |

## More challenging checks

- “I love this gift, but I am sad you are leaving.” Mixed emotions; the app must choose one label.
- “Great, another exam tomorrow.” Possible sarcasm. The model may read “great” literally.
- “I am not happy with what happened.” Checks whether negation affects the prediction.
- “کل بہت خوشی ہوئی” is Urdu. The model was trained on English text, so its prediction may be unreliable.

The expected emotion is a human interpretation, not a guaranteed model output. Discuss surprising predictions honestly.
