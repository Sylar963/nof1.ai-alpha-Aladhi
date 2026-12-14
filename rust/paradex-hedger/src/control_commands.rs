//! Parses dashboard commands from a fixed set of whole phrases.

/// Phrases the dashboard can display in command help.
pub(crate) const SUPPORTED_PHRASES: &[&str] = &[
    "help",
    "status",
    "show portfolio",
    "show positions",
    "show greeks",
    "show trades",
    "show hedge",
    "show pnl",
    "take 0.01",
    "cover 0.01 btc",
    "cover .01 btc",
    "buy back 0.01 btc",
    "buy back .01 btc",
];

/// BTC perpetual orders. AutoCover is never parsed from a browser quantity. Quantities are integer billionths of BTC.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ManualOrder {
    Cover,
    AutoCover(i64),
    Take(i64),
}

impl ManualOrder {
    pub(crate) fn amount(self) -> i64 {
        match self {
            Self::Cover => 10_000_000,
            Self::Take(n) | Self::AutoCover(n) => n,
        }
    }
    pub(crate) fn allowed_at(self, before: i64) -> bool {
        match self {
            Self::Cover => before <= -self.amount(),
            Self::AutoCover(n) => (1..=Self::Cover.amount()).contains(&n) && before <= -n,
            Self::Take(n) => {
                (1..=100_000_000).contains(&n)
                    && before <= 0
                    && before
                        .checked_sub(n)
                        .is_some_and(|after| after >= -300_000_000)
            }
        }
    }
    pub(crate) fn direction(self) -> &'static str {
        match self {
            Self::Cover | Self::AutoCover(_) => "buy",
            Self::Take(_) => "sell",
        }
    }
    pub(crate) fn reduce_only(self) -> bool {
        matches!(self, Self::Cover | Self::AutoCover(_))
    }
    pub(crate) fn signed(self, quantity: i64) -> i64 {
        if self.reduce_only() {
            quantity
        } else {
            -quantity
        }
    }
    pub(crate) fn btc(self) -> f64 {
        self.amount() as f64 / 1e9
    }
}

fn take_size(text: &str) -> Option<i64> {
    let number = text.strip_suffix(" btc").unwrap_or(text);
    let (whole, frac) = number.split_once('.').unwrap_or((number, ""));
    if number.ends_with('.')
        || frac.len() > 9
        || !whole
            .bytes()
            .chain(frac.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let nanos = format!("{whole}{frac:0<9}").parse::<i64>().ok()?;
    ManualOrder::Take(nanos).allowed_at(0).then_some(nanos)
}

/// A dashboard request with fixed venue and instrument.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ControlCommand {
    Help,
    Status,
    Portfolio,
    Greeks,
    Trades,
    Hedge,
    Order(ManualOrder),
    AutoExits(bool),
}

impl ControlCommand {
    /// Matches an entire single-line phrase, ignoring case, spaces, and tabs between words.
    pub(crate) fn parse(input: &str) -> Result<Self, &'static str> {
        if input.len() > 256 {
            return Err("Use one command of at most 256 bytes. Type help for examples.");
        }
        if input
            .bytes()
            .any(|byte| !byte.is_ascii_graphic() && !matches!(byte, b' ' | b'\t'))
        {
            return Err("Enter one command on a single line. Type help for examples.");
        }

        let phrase = input
            .split_ascii_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        match phrase.as_str() {
            "auto exits on" => Ok(Self::AutoExits(true)),
            "auto exits off" => Ok(Self::AutoExits(false)),
            "help" => Ok(Self::Help),
            "status" => Ok(Self::Status),
            "show portfolio" | "show positions" => Ok(Self::Portfolio),
            "show greeks" => Ok(Self::Greeks),
            "show trades" => Ok(Self::Trades),
            "show hedge" | "show pnl" => Ok(Self::Hedge),
            "cover 0.01 btc" | "cover .01 btc" | "buy back 0.01 btc" | "buy back .01 btc" => {
                Ok(Self::Order(ManualOrder::Cover))
            }
            _ if phrase.starts_with("take ") => take_size(&phrase[5..])
                .map(|n| Self::Order(ManualOrder::Take(n)))
                .ok_or("Use take followed by a positive quantity up to 0.10 BTC, for example take 0.01."),
            "" => Err("Enter a command such as status or show portfolio."),
            _ => Err("Unknown command. Try show portfolio, cover 0.01 BTC, or help."),
        }
    }

    /// Display name for the recognized action.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Help => "Command help",
            Self::Status => "Connection status",
            Self::Portfolio => "Portfolio positions",
            Self::Greeks => "Portfolio Greeks",
            Self::Trades => "Recent activity",
            Self::Hedge => "Current hedge and P&L",
            Self::AutoExits(true) => "Arm testnet auto exits",
            Self::AutoExits(false) => "Stop testnet auto exits",
            Self::Order(ManualOrder::AutoCover(_)) => "Automatic testnet buyback",
            Self::Order(ManualOrder::Cover) => "Cover 0.01 BTC on Thalex testnet",
            Self::Order(ManualOrder::Take(_)) => "Short BTC on Thalex testnet",
        }
    }

    /// DOM element the dashboard can focus for a read command.
    pub(crate) fn section(self) -> Option<&'static str> {
        match self {
            Self::Status => Some("account-feed"),
            Self::Portfolio => Some("positions-title"),
            Self::Greeks => Some("greeks-title"),
            Self::Trades => Some("activity-title"),
            Self::Hedge => Some("hedge-title"),
            Self::Help | Self::AutoExits(_) | Self::Order(_) => None,
        }
    }

    /// Indicates that submitting this command requests the fixed testnet order.
    pub(crate) fn is_order(self) -> bool {
        matches!(self, Self::Order(_))
    }
}

#[cfg(test)]
mod tests {
    use super::{ControlCommand, ManualOrder, SUPPORTED_PHRASES};

    #[test]
    fn parses_phrases_listed_in_help() {
        assert!(
            SUPPORTED_PHRASES
                .iter()
                .all(|phrase| ControlCommand::parse(phrase).is_ok())
        );
    }

    #[test]
    fn normalizes_uppercase_and_horizontal_spacing() {
        assert_eq!(
            ControlCommand::parse("\tBUY   BACK \t  .01 BTc  "),
            Ok(ControlCommand::Order(ManualOrder::Cover))
        );
        assert_eq!(
            ControlCommand::parse("  SHOW\tPOSITIONS"),
            Ok(ControlCommand::Portfolio)
        );
    }

    #[test]
    fn help_only_lists_explicit_order_examples() {
        let order_phrases: Vec<_> = SUPPORTED_PHRASES
            .iter()
            .copied()
            .filter(|phrase| ControlCommand::parse(phrase).is_ok_and(ControlCommand::is_order))
            .collect();
        assert_eq!(
            order_phrases,
            [
                "take 0.01",
                "cover 0.01 btc",
                "cover .01 btc",
                "buy back 0.01 btc",
                "buy back .01 btc"
            ]
        );
    }

    #[test]
    fn take_is_a_whole_command_with_exact_decimal_size() {
        for text in ["take 0.0075", " TAKE .0075 BTC", "take 0.007500000 btc"] {
            assert_eq!(
                ControlCommand::parse(text),
                Ok(ControlCommand::Order(ManualOrder::Take(7_500_000)))
            );
        }
        for text in [
            "take",
            "take 0",
            "take 1e-3",
            "take -1",
            "take 1.",
            "take 0.1 ETH",
            "take .0000000001",
            "take 0.1 then sell",
            "take 1 2",
            "take 1..2",
            "take NaN",
            "take +1",
        ] {
            assert!(ControlCommand::parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn take_limits_use_the_entire_observed_short() {
        assert!(ManualOrder::Take(100_000_000).allowed_at(-200_000_000));
        assert!(!ManualOrder::Take(100_000_000).allowed_at(-200_000_001));
        assert!(!ManualOrder::Take(1).allowed_at(1));
        assert!(ControlCommand::parse("take 0.100000001").is_err());
    }

    #[test]
    fn rejects_commands_outside_the_fixed_scope() {
        for input in [
            "take profit",
            "close all",
            "cover my short",
            "don't cover 0.01 btc",
            "cover 0.01 btc if profitable",
            "cover 0.01 btc then show pnl",
            "cover 0.01 btc\nshow pnl",
            "cover 0.01 btc\r",
            "cover 0.01 btc\0",
            "cover 0.01\u{00a0}btc",
            "cover 0.01 btc; echo done",
            "cover 0.01 btc $(whoami)",
            "cover 0.02 btc",
            "cover 0.015 btc",
            "cover 0.010 btc",
            "cover 0.01 eth",
            "cover 0.01 btc on mainnet",
            "cover 0.01 btc on paradex",
        ] {
            assert!(ControlCommand::parse(input).is_err(), "accepted {input:?}");
        }
    }

    #[test]
    fn enforces_input_length_limit_before_normalization() {
        let limit = format!("{}status", " ".repeat(250));
        assert_eq!(ControlCommand::parse(&limit), Ok(ControlCommand::Status));
        assert!(ControlCommand::parse(&format!("{limit} ")).is_err());
    }
}
