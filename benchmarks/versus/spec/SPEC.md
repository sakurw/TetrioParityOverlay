# Elements for the versus search (spec v1, 2026-12-27 06:40). Two independent implementations must agree: GPU (S/vsopt/gpu) and Rust (S/vsopt/rust).
Main rules RULE=1. All new weights have the default 0 (discount 1), and with defaults every move must be identical to the present program.

## A. Without knowledge of incoming garbage (the app can know all of it: own board, own combo, own B2B chain)
State along a line, besides the present one: combo c (clears in a row before this lock), chain n (hard clears since the last break).
- rule_attack(lock) = exactly the attack of play_versus RULE=1 (combo factor, surge, all clear); base_attack = the attack of RULE=0 for the same lock.
- Rewards per lock with a clear, added to the present ones: attack_extra * (rule_attack - base_attack - surge - 5*allclear) ; surge * surge_lines ; perfect_clear (exists, per all clear) ; spike * max(0, rule_attack - 4) ; clear_high * lines * H where H = max(0, tallest column before the lock - 10).
- discount d: every reward of the lock number i of the line (first = 0) times d^i, the final evaluation times d^(number of locks).
- Final evaluation, added: chain_len * min(n, 8) ; combo_len * min(c, 8) ; high * H ; high2 * H*H/10 ; holes_high * holes * H/10 ; dig_depth * (filled cells above the uppermost row that has a hole with exactly one empty cell, at most 20; 0 if there is no such row). H here from the final board.

## B. With known incoming garbage (needs a new reader in the app; a separate track, never mixed into A)
Known to the player: the own queue (amount and turn of arrival of each attack). NOT known: the hole column; the real column must never reach the search. In the search every queued attack gets a guessed column from the search seed, independent of the real one.
- The queue is simulated along the line with the rules of play_versus (cancel first, entry after a lock without a clear, delay, at most 8 rows). Nothing new arrives.
- Reward cancel * cancelled rows; final evaluation pending * rows still queued ; pending_high * rows still queued * H/10.
