(define (label i fizz buzz)
  (if fizz
      (if buzz 'fizzbuzz 'fizz)
      (if buzz 'buzz i)))

(define (countdown k reset)
  (if (eq? k 1) reset (- k 1)))

(define (fizzloop i n f b)
  (if (eq? i (+ n 1))
      nil
      (cons (label i (eq? f 1) (eq? b 1))
            (fizzloop (+ i 1) n (countdown f 3) (countdown b 5)))))

(define (fizzbuzz n)
  (fizzloop 1 n 3 5))

(fizzbuzz 15)
